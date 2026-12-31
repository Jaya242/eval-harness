"""Markdown report for a claim-verification run, rendered from the results dict."""
from __future__ import annotations


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _ci(ci) -> str:
    return "" if not ci else f" ({100 * ci[0]:.0f}-{100 * ci[1]:.0f}%)"


def _sort_key(model: dict):
    m = model["metrics"]
    acc = m["majority_accuracy"]
    return (acc is None, -(acc or 0), m["flip_rate"] if m["flip_rate"] is not None else 1)


def render(results: dict) -> str:
    paper, claims, models = results["paper"], results["claims"], results["models"]
    n_sup = sum(c["label"] == "supported" for c in claims)
    lines = [
        "# Claim verification report",
        "",
        f"Paper: `{paper['name']}` (fingerprint `{paper['fingerprint']}`, {paper['chars']} characters read"
        + (", **truncated**: only this part was shown to the models" if paper["truncated"] else "") + ")",
        f"Claims: {len(claims)} ({n_sup} supported, {len(claims) - n_sup} contradicted) | "
        f"runs per claim: {results['k_runs']} | seed: {results['seed']} | status: **{results['status']}**",
        *( [f"Claim wording: reworded by `{style['writer']}` ({style['reworded']} reworded, {style['kept_plain']} kept their plain wording)"]
           if (style := results.get("claim_style")) and "writer" in style
           else (["Claim wording: reused from an earlier run"] if style and style.get("source") == "reused" else []) ),
        "",
        "## Leaderboard",
        "",
        "| Model | Accuracy (majority of runs) | Correct in every run | Flip rate | False support | Evidence found in paper | Calls |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in sorted(models, key=_sort_key):
        x = m["metrics"]
        name = m["spec"] + ("" if m["status"] == "completed" else f" ({m['status']})")
        lines.append(
            f"| `{name}` | {pct(x['majority_accuracy'])}{_ci(x['majority_accuracy_ci95'])} | "
            f"{pct(x['correct_every_run'])} | {pct(x['flip_rate'])} | {pct(x['false_support_rate'])} | "
            f"{pct(x['evidence_valid_rate'])} | {m['calls_made']} |"
        )
    lines += [
        "",
        "- **Accuracy:** the share of claims where the most common verdict across the runs matches the label. "
        "The range is a 95% interval; with few claims it is wide.",
        "- **Flip rate:** the share of claims where the model did not give the same verdict every run (noise).",
        "- **False support:** how often the model called a *false* claim supported. This is the worst error.",
        "- **Evidence found in paper:** of the verdicts that quoted a passage, how many quotes really appear in the paper.",
        "",
        "## How far to trust this",
        "",
        "- The labels come from the paper by construction, not from a person. A supported claim is a sentence copied "
        "from the paper (an easy test); a contradicted claim is that sentence with one number, negation or word changed.",
        "- Some sentences depend on context outside themselves, so a few labels may be unfair. Read the claim list below.",
        *( ["- Reworded claims were checked by code (same numbers, the false edit kept, no long copied runs) but a rewrite "
            "can still shift the meaning slightly. The claim list shows both wordings so you can audit them."]
           if any("plain" in c for c in claims) else [] ),
        "- This ranks models on *this* paper and *this* claim set only. It is not a general ranking of the models.",
        "- Small claim sets give wide intervals. Models are not deterministic, so a rerun can differ.",
        "",
        "## Per model",
    ]
    for m in sorted(models, key=_sort_key):
        x = m["metrics"]
        lines += ["", f"### `{m['spec']}`", ""]
        if m["error"]:
            lines.append(f"Stopped early: {m['error']['type']} at {m['error']['at']}. "
                         f"Scores cover the {x['claims_scored']} claims it finished.")
        lines += [
            f"- Supported claims answered correctly: {pct(x['supported_recall'])}",
            f"- Contradicted claims answered correctly: {pct(x['contradicted_recall'])}",
            f"- Said \"not stated\": {pct(x['not_stated_rate'])} | unparseable replies: {pct(x['unparseable_rate'])}",
            f"- Quoted nothing with its verdict: {pct(x['evidence_missing_rate'])}",
        ]
        for kind, v in x["contradicted_by_kind"].items():
            lines.append(f"- Contradicted by {kind} change: {v['correct']} of {v['total']} caught")
    show_plain = any("plain" in c for c in claims)
    lines += ["", "## Claim set", "",
              "| id | label | change | claim shown to models |" + (" plain wording |" if show_plain else ""),
              "|---|---|---|---|" + ("---|" if show_plain else "")]
    for c in claims:
        row = f"| {c['id']} | {c['label']} | {c['kind']} | {c['text'].replace('|', '/')} |"
        if show_plain:
            row += f" {c.get('plain', '').replace('|', '/')} |"
        lines.append(row)
    return "\n".join(lines) + "\n"
