"""Scores for one model's run. Everything is computed from the recorded calls."""
from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

from evalharness.claimcheck.claims import CONTRADICTED, SUPPORTED, Claim
from evalharness.claimcheck.verify import Call


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a proportion; wide when there are few claims."""
    if total == 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _majority(calls: Sequence[Call]) -> str | None:
    """The most common valid verdict, or None when there is none or two tie for first."""
    counts = Counter(c.verdict for c in calls if c.verdict is not None).most_common(2)
    if not counts or (len(counts) == 2 and counts[0][1] == counts[1][1]):
        return None
    return counts[0][0]


def compute(claims: Sequence[Claim], trials: Mapping[str, Sequence[Call]]) -> dict:
    """Metrics over the claims the model fully answered. Rates are ``None`` when undefined."""
    done = [c for c in claims if trials.get(c.id)]
    calls_total = correct_calls = 0
    majority_correct = all_correct = flipped = 0
    by_label: dict[str, Counter] = {SUPPORTED: Counter(), CONTRADICTED: Counter()}
    by_kind: dict[str, list[int]] = {}
    unparseable = evidence_ok = evidence_bad = evidence_missing = 0
    multi_run = False
    for claim in done:
        calls = trials[claim.id]
        multi_run = multi_run or len(calls) > 1
        hits = [c.verdict == claim.label for c in calls]
        calls_total += len(calls)
        correct_calls += sum(hits)
        all_correct += all(hits)
        is_majority_correct = _majority(calls) == claim.label
        majority_correct += is_majority_correct
        if claim.label == CONTRADICTED:
            kind = by_kind.setdefault(claim.kind, [0, 0])
            kind[0] += is_majority_correct
            kind[1] += 1
        if len({c.verdict for c in calls}) > 1:
            flipped += 1
        for c in calls:
            by_label[claim.label][c.verdict] += 1
            if c.verdict is None:
                unparseable += 1
            elif c.verdict != "not_stated":
                if not c.evidence_given:
                    evidence_missing += 1
                elif c.evidence_valid:
                    evidence_ok += 1
                else:
                    evidence_bad += 1
    n = len(done)
    sup, con = by_label[SUPPORTED], by_label[CONTRADICTED]
    cited = evidence_ok + evidence_bad + evidence_missing
    return {
        "claims_scored": n,
        "calls": calls_total,
        "majority_accuracy": _rate(majority_correct, n),
        "majority_accuracy_ci95": wilson(majority_correct, n),
        "call_accuracy": _rate(correct_calls, calls_total),
        "correct_every_run": _rate(all_correct, n),
        "flip_rate": _rate(flipped, n) if multi_run else None,
        "supported_recall": _rate(sup["supported"], sum(sup.values())),
        "contradicted_recall": _rate(con["contradicted"], sum(con.values())),
        "false_support_rate": _rate(con["supported"], sum(con.values())),
        "not_stated_rate": _rate(sup["not_stated"] + con["not_stated"], calls_total),
        "unparseable_rate": _rate(unparseable, calls_total),
        "evidence_valid_rate": _rate(evidence_ok, cited),
        "evidence_missing_rate": _rate(evidence_missing, cited),
        "contradicted_by_kind": {k: {"correct": v[0], "total": v[1]} for k, v in sorted(by_kind.items())},
    }
