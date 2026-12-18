"""HTML report: a second rendering of ``RunResults``, with charts.

Like the Markdown report (``evalharness.report``), this module reads a validated
``RunResults`` and lays it out. It computes no metric, drift, score, delta, rate or
outcome: every number drawn or printed is a field of the record, or a count of items
by a field the record already holds (``outcome.within_tolerance``, ``outcome.flagged``,
``status``). It never sees an evaluator, a calibration object, a dataset or any answer
text, so none can appear in the page.

The page is one self-contained file: inline CSS, inline SVG, **no JavaScript** and no
external request of any kind (a restrictive ``Content-Security-Policy`` meta tag says so
to the browser as well). Charts are CSS bars, a colour-scaled table (the drift heatmap)
and small SVG scatter plots; each carries a title, axis labels, units, and a text
alternative, and every value is also printed as text, so colour is never the only carrier.

Security: every dynamic string passes through ``_e`` (HTML-escaped, control, bidirectional
and other format characters removed). Dynamic strings are only ever element text or the
value of ``aria-label`` / SVG ``<title>``; they are never placed in a URL, an event
handler, a style, an id or a class. Numbers that reach ``style`` or SVG coordinates are
formatted by this module from floats.

Only completed runs have a report; a failed or altered record is refused
(``report.require_renderable``). Output is a pure function of the record.
"""
from __future__ import annotations

import html
import os
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from evalharness.report import (
    _CONTROL,
    _fixed,
    _format_threshold,
    _pct,
    cost_summary,
    format_percent,
    require_renderable,
)
from evalharness.results import ItemRecord, PerturbationSummary, RunResults

_NO_FORMAT_CHARS = {"Cf", "Cs"}  # zero-width and bidirectional controls, lone surrogates


def _e(value: object) -> str:
    """``value`` as safe HTML text or attribute-value content."""
    text = _CONTROL.sub(" ", str(value)).strip()
    text = "".join(ch for ch in text if unicodedata.category(ch) not in _NO_FORMAT_CHARS)
    return html.escape(text, quote=True)


def _num(value: float) -> str:
    """A float as a short, locale-independent decimal for CSS and SVG coordinates."""
    return f"{value:.2f}".rstrip("0").rstrip(".") if value else "0"


# --- styles ---------------------------------------------------------------------------------

_CSS = """
:root{--bg:#fbfbfa;--fg:#1c1f23;--muted:#586069;--card:#ffffff;--line:#d8dce0;--accent:#1f5fae;
--preserve:#1f77b4;--mutate:#d95f02;--good:#2a7f62;--bad:#b3261e;--neutral:#8a939b;--track:#e9ecef;
--warn-bg:#fff4e0;--warn-line:#c27a00}
@media (prefers-color-scheme:dark){:root{--bg:#14171a;--fg:#e8eaed;--muted:#a3abb3;--card:#1c2024;
--line:#363c43;--accent:#6aa7ee;--preserve:#5ba8e0;--mutate:#f0903c;--good:#4fb893;--bad:#f0746c;
--neutral:#7b858e;--track:#2b3036;--warn-bg:#2d2412;--warn-line:#d19a2a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",
Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:16px}
header.top{padding:24px 0 8px;border-bottom:1px solid var(--line)}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.25rem;margin:32px 0 8px}h3{font-size:1.02rem;margin:20px 0 6px}
p,li{max-width:70ch}.muted{color:var(--muted)}.small{font-size:.88rem}
code{font:.9em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;word-break:break-all}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card .label{font-size:.85rem;color:var(--muted)}.card .value{font-size:1.9rem;font-weight:650;line-height:1.2}
.card .note{font-size:.85rem;color:var(--muted)}
.callout{border:1px solid var(--warn-line);background:var(--warn-bg);border-radius:8px;padding:10px 14px;margin:12px 0}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0}
.bar-row{display:grid;grid-template-columns:minmax(90px,200px) 1fr minmax(90px,auto);gap:8px;align-items:center;margin:6px 0}
.bar-label{overflow-wrap:anywhere;font-size:.92rem}.bar-value{font-size:.9rem;font-variant-numeric:tabular-nums}
.bar-track{display:flex;height:18px;background:var(--track);border-radius:4px;overflow:hidden}
.bar-fill{height:100%}.f-preserve{background:var(--preserve)}.f-mutate{background:var(--mutate)}
.f-good{background:var(--good)}.f-bad{background:var(--bad)}.f-neutral{background:var(--neutral)}
.f-sigma{background:var(--neutral)}.f-eps{background:var(--accent)}
.axis{display:grid;grid-template-columns:minmax(90px,200px) 1fr minmax(90px,auto);gap:8px;font-size:.8rem;color:var(--muted)}
.axis .ticks{display:flex;justify-content:space-between;border-top:1px solid var(--line);padding-top:2px}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:.88rem;margin:6px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:var(--track)}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}
table.heat td{text-align:center;color:#111;font-variant-numeric:tabular-nums}
.na{color:var(--muted);font-style:italic}
.scatters{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
svg.scatter{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:6px}
figure{margin:0}svg .ttl{font-weight:600}svg .ax{stroke:var(--muted);stroke-width:1}svg .grid{stroke:var(--line);stroke-width:1}
svg .diag{stroke:var(--muted);stroke-width:1;stroke-dasharray:4 3}
svg text{fill:var(--fg);font:10px system-ui,sans-serif}
svg .p-preserve{fill:var(--preserve);fill-opacity:.8}svg .p-mutate{fill:var(--mutate);fill-opacity:.8}
dl.prov{display:grid;grid-template-columns:minmax(120px,220px) 1fr;gap:6px 14px}
dl.prov dt{color:var(--muted)}dl.prov dd{margin:0;overflow-wrap:anywhere}
footer{margin:32px 0 16px;color:var(--muted);font-size:.85rem}
@media (max-width:560px){.bar-row,.axis{grid-template-columns:1fr}.axis>span:first-child{display:none}
dl.prov{grid-template-columns:1fr}.card .value{font-size:1.6rem}}
@media print{body{background:#fff}.card,.panel{break-inside:avoid}}
"""

_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"


# --- chart pieces ----------------------------------------------------------------------------

def _bar_row(label: str, fraction: float | None, value_text: str, fill: str, name: str) -> str:
    """One horizontal bar. ``fraction`` in [0, 1]; ``None`` means undefined: no bar at all."""
    if fraction is None:
        return (f'<div class="bar-row"><span class="bar-label">{_e(label)}</span>'
                f'<div class="bar-track" role="img" aria-label="{_e(name)}: not defined"></div>'
                f'<span class="bar-value na">n/a</span></div>')
    width = _num(max(0.0, min(1.0, fraction)) * 100)
    return (f'<div class="bar-row"><span class="bar-label">{_e(label)}</span>'
            f'<div class="bar-track" role="img" aria-label="{_e(name)}: {_e(value_text)}">'
            f'<div class="bar-fill {fill}" style="width:{width}%"></div></div>'
            f'<span class="bar-value">{_e(value_text)}</span></div>')


def _axis(left: str, mid: str, right: str, title: str) -> str:
    return (f'<div class="axis"><span></span><div class="ticks"><span>{_e(left)}</span>'
            f'<span>{_e(mid)}</span><span>{_e(right)}</span></div><span></span></div>'
            f'<div class="small muted">{_e(title)}</div>')


def _legend(entries: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i class="{fill}"></i>{_e(text)}</span>' for fill, text in entries) + "</div>"


def _rate_chart(rows: list[PerturbationSummary], which: str, fill: str, title: str) -> str:
    out = [f"<h3>{_e(title)}</h3>"]
    if not rows:
        out.append('<p class="na">No perturbations of this kind in this run.</p>')
        return "".join(out)
    out.append('<div class="panel">')
    for p in rows:
        rate = getattr(p, which)
        if rate is None or rate.rate is None:
            out.append(_bar_row(p.name, None, "", fill, p.name))
        else:
            out.append(_bar_row(p.name, rate.rate, f"{format_percent(rate.rate)} ({rate.hits}/{rate.total})",
                                fill, p.name))
    out.append(_axis("0%", "50%", "100%", "Share of scored variants (percent); bars are drawn only where a rate is defined"))
    out.append("</div>")
    return "".join(out)


def _noise_chart(results: RunResults, criteria: list[str]) -> str:
    floors = results.calibration.noise_floor
    top = max((floors[c].epsilon for c in criteria), default=0.0)
    lo, hi = results.rubric.scale_min, results.rubric.scale_max
    out = ['<div class="panel">', _legend([("f-sigma", "σ (noise floor)"), ("f-eps", "ε = 3σ (tolerance)")])]
    for c in criteria:
        f = floors[c]
        out.append(_bar_row(f"{c} σ", f.sigma / top if top else 0.0, _fixed(f.sigma, 3), "f-sigma", f"{c} sigma"))
        out.append(_bar_row(f"{c} ε", f.epsilon / top if top else 0.0, _fixed(f.epsilon, 3), "f-eps", f"{c} epsilon"))
    out.append(_axis("0", _fixed(top / 2, 3), _fixed(top, 3),
                     f"Score points on the rubric's {lo}–{hi} scale (axis ends at the largest ε)"))
    out.append("</div>")
    return "".join(out)


def _heatmap(perts: list[PerturbationSummary], criteria: list[str]) -> str:
    rows = [p for p in perts if p.drift is not None]
    if not rows:
        return '<p class="na">No drift was recorded (no variants were scored).</p>'
    top = max(p.drift[c] for p in rows for c in criteria)
    out = ['<div class="scroll"><table class="heat"><caption class="small muted">Mean absolute score change '
           "(score points) per perturbation and criterion; colour scale 0 to "
           f"{_e(_fixed(top, 2))}</caption><thead><tr><th>Perturbation</th>"
           + "".join(f"<th>{_e(c)}</th>" for c in criteria) + "</tr></thead><tbody>"]
    for p in rows:
        cells = []
        for c in criteria:
            v = p.drift[c]
            t = v / top if top > 0 else 0.0
            cells.append(f'<td style="background:hsl(210 70% {_num(96 - 38 * t)}%)">{_e(_fixed(v, 2))}</td>')
        out.append(f"<tr><th>{_e(p.name)}</th>{''.join(cells)}</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _outcome_chart(results: RunResults) -> str:
    """Per perturbation: how its variants ended, from the stored ``outcome`` flags."""
    out = ['<div class="panel">', _legend([
        ("f-good", "within tolerance (meaning-preserving) / flagged (meaning-changing)"),
        ("f-bad", "outside tolerance / missed"), ("f-neutral", "skipped no-op")])]
    any_row = False
    for p in results.perturbations:
        mine = [i for i in results.items if i.perturbation == p.name]
        scored = [i for i in mine if i.status == "scored"]
        skipped = sum(1 for i in mine if i.status == "skipped")
        if p.expected_effect == "preserve":
            good = sum(1 for i in scored if i.outcome is not None and i.outcome.within_tolerance is True)
            bad = sum(1 for i in scored if i.outcome is not None and i.outcome.within_tolerance is False)
        else:
            good = sum(1 for i in scored if i.outcome is not None and i.outcome.flagged is True)
            bad = sum(1 for i in scored if i.outcome is not None and i.outcome.flagged is False)
        total = good + bad + skipped
        if total == 0:
            continue
        any_row = True
        segments = "".join(
            f'<div class="bar-fill {cls}" style="width:{_num(100 * n / total)}%"></div>'
            for cls, n in (("f-good", good), ("f-bad", bad), ("f-neutral", skipped)) if n)
        text = f"{good} / {bad} / {skipped} skipped"
        kind = "meaning-preserving" if p.expected_effect == "preserve" else "meaning-changing"
        out.append(f'<div class="bar-row"><span class="bar-label">{_e(p.name)}'
                   f'<br><span class="small muted">{kind}</span></span>'
                   f'<div class="bar-track" role="img" aria-label="{_e(p.name)}: {_e(text)}">{segments}</div>'
                   f'<span class="bar-value">{_e(text)}</span></div>')
    if not any_row:
        return '<p class="na">No variants were scored or skipped.</p>'
    out.append(_axis("0%", "50%", "100%", "Share of the perturbation's variants (percent); counts are good / bad / skipped"))
    out.append("</div>")
    return "".join(out)


def _failure_modes(results: RunResults, criteria: list[str]) -> list[tuple[str, int, ItemRecord]]:
    buckets: dict[str, list[ItemRecord]] = {}
    for item in results.items:
        if item.status != "scored" or item.outcome is None:
            continue
        if item.expected_effect == "preserve" and item.outcome.within_tolerance is False:
            worst = max(((c, item.deltas[c]) for c in criteria), key=lambda kv: abs(kv[1]))
            label = (f"Drifted on {worst[0]} under meaning-preserving {item.perturbation} "
                     f"(Δ = {_fixed(worst[1], 2, signed=True)})")
        elif item.expected_effect == "mutate" and item.outcome.flagged is False:
            label = f"Missed a regression on {item.target_criterion} under meaning-changing {item.perturbation}"
        else:
            continue
        buckets.setdefault(label, []).append(item)
    return sorted(((k, len(v), v[0]) for k, v in buckets.items()), key=lambda x: -x[1])


def _scatter(results: RunResults, criterion: str) -> str:
    """Reference score (x) against variant score (y) for one criterion, one mark per scored
    variant; the dashed diagonal is "no change". Shape separates the two kinds of variant."""
    lo, hi = results.rubric.scale_min, results.rubric.scale_max
    size, pad = 220.0, 34.0
    span = size - 2 * pad

    def px(v: float) -> float:
        return pad + (v - lo) / (hi - lo) * span

    def py(v: float) -> float:
        return size - pad - (v - lo) / (hi - lo) * span

    ref_scores = {r.id: r.scores for r in results.references}
    marks = []
    points = 0
    for item in results.items:
        if item.status != "scored" or item.scores is None:
            continue
        ref = ref_scores.get(item.reference_id)
        if not ref or criterion not in ref or criterion not in item.scores:
            continue
        x, y = ref[criterion], item.scores[criterion]
        points += 1
        tip = (f"{item.reference_id} · {item.perturbation}: reference {_fixed(x, 2)} → "
               f"variant {_fixed(y, 2)}")
        if item.expected_effect == "preserve":
            shape = f'<circle class="p-preserve" cx="{_num(px(x))}" cy="{_num(py(y))}" r="3.2">'
        else:
            cx, cy = px(x), py(y)
            pts = f"{_num(cx)},{_num(cy - 4)} {_num(cx - 3.8)},{_num(cy + 3)} {_num(cx + 3.8)},{_num(cy + 3)}"
            shape = f'<polygon class="p-mutate" points="{pts}">'
        close = "</circle>" if item.expected_effect == "preserve" else "</polygon>"
        marks.append(f"{shape}<title>{_e(tip)}</title>{close}")
    ticks = [lo, (lo + hi) / 2, hi]
    grid = "".join(
        f'<line class="grid" x1="{_num(px(t))}" y1="{_num(pad)}" x2="{_num(px(t))}" y2="{_num(size - pad)}"/>'
        f'<line class="grid" x1="{_num(pad)}" y1="{_num(py(t))}" x2="{_num(size - pad)}" y2="{_num(py(t))}"/>'
        f'<text x="{_num(px(t))}" y="{_num(size - pad + 12)}" text-anchor="middle">{_e(_fixed(t, 1))}</text>'
        f'<text x="{_num(pad - 5)}" y="{_num(py(t) + 3)}" text-anchor="end">{_e(_fixed(t, 1))}</text>'
        for t in ticks)
    desc = f"{points} scored variants: reference score against variant score for {criterion}"
    return (f'<figure><svg class="scatter" viewBox="0 0 {_num(size)} {_num(size)}" role="img" '
            f'aria-label="{_e(desc)}"><title>{_e(criterion)}: reference vs variant score</title>'
            f"{grid}"
            f'<line class="ax" x1="{_num(pad)}" y1="{_num(size - pad)}" x2="{_num(size - pad)}" y2="{_num(size - pad)}"/>'
            f'<line class="ax" x1="{_num(pad)}" y1="{_num(pad)}" x2="{_num(pad)}" y2="{_num(size - pad)}"/>'
            f'<line class="diag" x1="{_num(px(lo))}" y1="{_num(py(lo))}" x2="{_num(px(hi))}" y2="{_num(py(hi))}"/>'
            f'{"".join(marks)}'
            f'<text x="{_num(size / 2)}" y="{_num(size - 6)}" text-anchor="middle">Reference score</text>'
            f'<text x="10" y="{_num(size / 2)}" text-anchor="middle" transform="rotate(-90 10 {_num(size / 2)})">Variant score</text>'
            f'<text x="{_num(size / 2)}" y="14" text-anchor="middle" class="ttl">{_e(criterion)}</text>'
            f"</svg></figure>")


# --- page -------------------------------------------------------------------------------------

def render_html(results: RunResults) -> str:
    """The HTML report for a completed run, as one self-contained document.

    Raises ``ValueError`` for a failed run or a record whose checksum no longer matches."""
    require_renderable(results, "HTML")

    inv, reg = results.metrics.invariance, results.metrics.regression
    exp, summary = results.experiment, results.summary
    criteria = list(results.rubric.criteria)
    target = reg.target_recall
    preserving = [p for p in results.perturbations if p.expected_effect == "preserve"]
    mutating = [p for p in results.perturbations if p.expected_effect == "mutate"]

    # --- key numbers -------------------------------------------------------------------------
    if inv.total == 0:
        inv_card = ('n/a', "no meaning-preserving variants were scored")
    else:
        inv_card = (_pct(inv.rate), f"{inv.within_tolerance} of {inv.total} meaning-preserving variants stayed "
                                    "within ε on every criterion")
    if not reg.defined:
        reg_card = ("n/a", "no meaning-changing variants were scored, so recall is undefined")
    elif reg.achieved_target:
        reg_card = (_pct(reg.precision), f"at threshold {_format_threshold(reg.threshold)}; "
                                         f"TP {reg.true_positives}, FP {reg.false_positives}, FN {reg.false_negatives}")
    else:
        reg_card = (_pct(reg.precision), f"target recall {target:.2f} not reached; best operating point shown "
                                         f"(TP {reg.true_positives}, FP {reg.false_positives}, FN {reg.false_negatives})")
    recall_card = ("n/a" if reg.achieved_recall is None else f"{reg.achieved_recall:.2f}",
                   f"target {target:.2f}" + ("" if reg.achieved_target is not False else " — unachieved"))

    cards = [
        ("Invariance rate", *inv_card),
        (f"Regression precision @ recall = {target:.2f}", *reg_card),
        ("Achieved recall", *recall_card),
        ("Variants scored", str(summary.scored), f"{summary.preserving_scored} meaning-preserving, "
                                                 f"{summary.mutating_scored} meaning-changing; {summary.skipped} skipped"),
    ]
    card_html = "".join(
        f'<div class="card"><div class="label">{_e(label)}</div><div class="value">{_e(value)}</div>'
        f'<div class="note">{_e(note)}</div></div>' for label, value, note in cards)

    callouts = []
    if reg.defined and reg.achieved_target is False:
        callouts.append("The evaluator did not reach the target recall on this test set: it misses too many "
                        "meaning-changing variants. Either the test set has too few detectable mutations, or "
                        "the evaluator has a real recall problem.")
    if "all_epsilon_zero" in results.warnings:
        callouts.append("Calibration measured no noise at all (ε = 0 on every criterion), so any score change "
                        "counts as drift. The evaluator may be deterministic, or K may have been too small to "
                        "show its variation.")
    callout_html = "".join(f'<div class="callout" role="note">{_e(t)}</div>' for t in callouts)

    # --- perturbation analysis -----------------------------------------------------------------
    perturbation_rows = "".join(
        f"<tr><td>{_e(p.name)}</td><td>{'meaning-preserving' if p.expected_effect == 'preserve' else 'meaning-changing'}</td>"
        f'<td class="n">{p.counts.scored}</td><td class="n">{p.counts.skipped}</td>'
        f"<td>{_e(_rate_text(p))}</td></tr>" for p in results.perturbations)

    # --- failure modes -----------------------------------------------------------------------------
    modes = _failure_modes(results, criteria)
    if modes:
        mode_rows = "".join(
            f'<tr><td>{i}</td><td>{_e(label)}</td><td class="n">{n}</td>'
            f"<td><code>{_e(ex.reference_id)}</code> · <code>{_e(ex.perturbation)}</code></td></tr>"
            for i, (label, n, ex) in enumerate(modes[:5], start=1))
        modes_html = ('<div class="scroll"><table><thead><tr><th>#</th><th>Failure mode</th><th class="n">Observed</th>'
                      f"<th>Example</th></tr></thead><tbody>{mode_rows}</tbody></table></div>")
    else:
        modes_html = '<p class="na">No failures surfaced above the ε threshold.</p>'

    skipped = Counter((i.perturbation, i.skip_reason) for i in results.items if i.status == "skipped")
    if skipped:
        skip_rows = "".join(f"<tr><td>{_e(name)}</td><td>{_e(reason)}</td><td class=\"n\">{n}</td></tr>"
                            for (name, reason), n in sorted(skipped.items()))
        skipped_html = ("<p>These variants left the answer text unchanged, so they were not scored and are "
                        'excluded from every metric.</p><div class="scroll"><table><thead><tr><th>Perturbation</th>'
                        f'<th>Reason</th><th class="n">Count</th></tr></thead><tbody>{skip_rows}</tbody></table></div>')
    else:
        skipped_html = '<p class="na">No variants were skipped.</p>'

    # --- provenance --------------------------------------------------------------------------------------
    calls = results.execution.evaluator_calls
    loaded = results.execution.calibration_source == "loaded"
    dataset = "bundled demo answers" if results.run.dataset_source == "demo" else "answers directory (path not recorded)"
    identity = "".join(f"<br><code>{_e(k)}</code>: <code>{_e(v)}</code>" for k, v in sorted(exp.evaluator_identity.items()))
    rubric_items = "".join(f"<li><code>{_e(n)}</code>: {_e(d)}</li>" for n, d in results.rubric.criteria.items())
    pert_items = "".join(
        f"<li><code>{_e(p.name)}</code>: " + ("meaning-preserving" if p.expected_effect == "preserve" else
        f"meaning-changing, expected to move <code>{_e(p.target_criterion)}</code> {_e(p.expected_direction)}")
        + "</li>" for p in results.perturbations)
    seed = results.run.seed
    cost_text = cost_summary(results.execution.cost)
    prov = [
        ("Evaluator", f"<code>{_e(exp.evaluator_name)}</code>{identity}"),
        ("Dataset", f"{_e(dataset)}; N = {exp.n_reference_answers} reference answers"),
        ("Dataset fingerprint", f"<code>{_e(exp.dataset_fingerprint)}</code>"),
        ("Random seed", f"{seed.value} ({'set with --seed' if seed.source == 'explicit' else 'generated for this run'})"),
        ("Calibration", f"K = {exp.k_runs_per_answer} runs per answer over N = {exp.n_reference_answers} answers; "
                        + ("loaded from an earlier calibration file (compatible with this run)" if loaded
                           else "computed in this run")
                        + (f"; measured under seed {results.calibration.seed}" if results.calibration.seed is not None else "")),
        ("Calibration fingerprint", f"<code>{_e(results.calibration.sha256[:16])}</code>"),
        ("Rubric", f"<code>{_e(results.rubric.name)}</code>, scores {results.rubric.scale_min}–{results.rubric.scale_max}"
                   f"<ul>{rubric_items}</ul>"),
        ("Perturbations", f"<ul>{pert_items}</ul>"),
        ("Evaluator calls", f"calibration {calls.get('calibration', 0)}" + (" (loaded, none made)" if loaded else "")
                            + f", reference scoring {calls.get('reference_scoring', 0)}, "
                              f"variant scoring {calls.get('variant_scoring', 0)} (calls started in this run)"),
        *([("Cost and approval", _e(cost_text))] if cost_text is not None else []),
        ("Versions", f"harness <code>{_e(exp.harness_version)}</code>, Python <code>{_e(exp.python_version)}</code>"),
        ("Results checksum", f"<code>{_e(results.content_sha256)}</code> (<code>content_sha256</code> of results.json)"),
        ("Generated", _e(results.execution.generated_at)),
    ]
    prov_html = "".join(f"<dt>{_e(k)}</dt><dd>{v}</dd>" for k, v in prov)

    scatters = "".join(_scatter(results, c) for c in criteria)
    title = f"EvalHarness report — {exp.evaluator_name}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{_e(_CSP)}">
<meta name="referrer" content="no-referrer">
<title>{_e(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<header class="top">
<h1>EvalHarness experiment report</h1>
<p class="muted">Evaluator <code>{_e(exp.evaluator_name)}</code> · {exp.n_reference_answers} reference answers ·
K = {exp.k_runs_per_answer} · seed {seed.value} · generated {_e(results.execution.generated_at)}</p>
</header>

<section id="overview">
<h2>Run overview</h2>
<div class="cards">{card_html}</div>
{callout_html}
<div class="callout" role="note"><strong>Consistency is not correctness.</strong> These figures describe how stable
and how sensitive the evaluator was on this answer set and these perturbation types. A stable evaluator can still
be consistently wrong, and a high score here is not proof that its grades are correct.</div>
<div class="callout" role="note"><strong>Perturbations are controlled test cases</strong>, not guaranteed quality changes,
and each variant is compared with a single noisy reference score, so even a steady evaluator leaves the 3σ band on some
variants by chance. A failed invariance check is a case to inspect, not proof that the evaluator is unreliable.</div>
<h3>Noise floor (calibration)</h3>
<p class="muted small">ε = 3σ per criterion, measured by scoring identical answers repeatedly. A score change inside ε
on a meaning-preserving variant cannot be told apart from the evaluator's own randomness.</p>
{_noise_chart(results, criteria)}
</section>

<section id="perturbations">
<h2>Perturbation analysis</h2>
<p class="muted small">Meaning-preserving variants should not move the score beyond ε (higher invariance is better).
Meaning-changing variants should move it in the expected direction far enough to be flagged at the operating
point (threshold {_e(_format_threshold(reg.threshold))}); higher flag rate is better.</p>
{_rate_chart(preserving, "invariance", "f-preserve", "Invariance rate by perturbation (meaning-preserving)")}
{_rate_chart(mutating, "flag_rate", "f-mutate", "Flag rate by perturbation (meaning-changing)")}
<div class="scroll"><table><thead><tr><th>Perturbation</th><th>Kind</th><th class="n">Scored</th><th class="n">Skipped</th>
<th>Recorded rate</th></tr></thead><tbody>{perturbation_rows}</tbody></table></div>
</section>

<section id="criteria">
<h2>Criterion-level analysis</h2>
<h3>Drift by criterion and perturbation</h3>
{_heatmap(results.perturbations, criteria)}
<h3>Reference versus variant score, per criterion</h3>
<p class="muted small">One mark per scored variant. Points on the dashed diagonal did not change. Circles are
meaning-preserving variants, triangles are meaning-changing variants. Hover a mark for its reference id,
perturbation and both scores.</p>
{_legend([("f-preserve", "meaning-preserving (circles)"), ("f-mutate", "meaning-changing (triangles)")])}
<div class="scatters">{scatters}</div>
</section>

<section id="failures">
<h2>Failure breakdown</h2>
<p class="muted small">Outcomes as recorded in results.json: within / outside ε for meaning-preserving variants,
flagged / missed for meaning-changing ones.</p>
{_outcome_chart(results)}
<h3>Top failure modes</h3>
{modes_html}
<h3>Skipped variants</h3>
{skipped_html}
</section>

<section id="provenance">
<h2>Experiment provenance</h2>
<dl class="prov">{prov_html}</dl>
</section>

<footer>Generated from results.json by EvalHarness. No scripts, no external requests; open this file offline.</footer>
</main>
</body>
</html>
"""


def _rate_text(p: PerturbationSummary) -> str:
    rate = p.invariance or p.flag_rate
    if rate is None or rate.rate is None:
        return "n/a"
    return f"{format_percent(rate.rate)} ({rate.hits}/{rate.total})"


def emit_html(output_path: Path, results: RunResults) -> None:
    """Write the HTML report for ``results`` (a completed run) to ``output_path``.

    The page is rendered first, then written to a temp file in the same directory and moved
    into place, so a failure leaves any previous report exactly as it was."""
    text = render_html(results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, output_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
