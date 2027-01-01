"""Turn finished model runs into the results dict that the report, the CLI and the web page share."""
from __future__ import annotations

from typing import Sequence

from evalharness import __version__
from evalharness.claimcheck import metrics as metrics_mod
from evalharness.claimcheck.claims import Claim
from evalharness.claimcheck.source import fingerprint
from evalharness.claimcheck.verify import ModelRun


def build_results(
    paper_name: str,
    text: str,
    truncated: bool,
    seed: int,
    k_runs: int,
    claims: Sequence[Claim],
    claim_style: dict | None,
    runs: Sequence[ModelRun],
) -> dict:
    models = []
    for run in runs:
        status = "failed" if run.error and not any(run.trials.values()) else ("partial" if run.error else "completed")
        models.append({
            "spec": run.spec, "status": status, "error": run.error, "calls_made": run.calls_made,
            "metrics": metrics_mod.compute(claims, run.trials),
            "trials": {cid: [c.to_dict() for c in calls] for cid, calls in run.trials.items()},
        })
    statuses = {m["status"] for m in models}
    results = {
        "tool": "evalguard-claimcheck", "harness_version": __version__,
        "status": "completed" if statuses == {"completed"} else ("failed" if statuses == {"failed"} else "partial"),
        "paper": {"name": paper_name, "fingerprint": fingerprint(text), "chars": len(text), "truncated": truncated},
        "seed": seed, "k_runs": k_runs,
        "claims": [c.to_dict() for c in claims], "models": models,
    }
    if claim_style:
        results["claim_style"] = claim_style
    return results
