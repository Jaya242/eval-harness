"""``evalharness verify``: compare models on checking claims against one paper."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional

import typer

from evalharness.claimcheck import report as report_mod
from evalharness.claimcheck.claims import generate_claims
from evalharness.claimcheck.providers import ProviderError, make_provider, parse_spec
from evalharness.claimcheck.source import (
    PaperError, fingerprint, load_paper, strip_references, truncate_at_sentence,
)
from evalharness.claimcheck.runner import build_results
from evalharness.claimcheck.reuse import ReuseError, load_claims
from evalharness.claimcheck.reword import reword_claims
from evalharness.claimcheck.verify import error_label, run_model
from evalharness.experiment import new_seed, validate_seed

RESULTS_FILENAME = "verify_results.json"
REPORT_FILENAME = "verify_report.md"


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def verify(
    paper: Path = typer.Option(..., "--paper", help="The paper to check claims against: .pdf, .txt or .md."),
    model: List[str] = typer.Option(..., "--model", help="provider:model (anthropic, openai or gemini). Repeat to compare several."),
    n_claims: int = typer.Option(10, "--n-claims", min=1, max=50, help="Pairs of claims to build; each pair is one true and one false claim."),
    k_runs: int = typer.Option(3, "--k-runs", min=1, help="Times each claim is asked; 2 or more measures noise."),
    seed: Optional[int] = typer.Option(None, "--seed", min=0, help="Seed for choosing the claims (random if omitted)."),
    max_chars: int = typer.Option(60000, "--max-chars", min=2000, help="Most paper characters shown to a model."),
    min_gap: Optional[float] = typer.Option(None, "--min-gap", min=0.0, help="Seconds between calls (default: 4.5 for gemini, 0 otherwise)."),
    price_per_call: Optional[float] = typer.Option(None, "--price-per-call", min=0.0, help="Your estimate of USD per call, used only for the cost shown before the run. Use 0 on a free tier."),
    accept_unknown_cost: bool = typer.Option(False, "--accept-unknown-cost", help="Run although no --price-per-call was given."),
    estimate: bool = typer.Option(False, "--estimate", help="Show the plan and stop. Makes no model calls."),
    yes: bool = typer.Option(False, "--yes", help="Approve the plan without asking."),
    reword_with: Optional[str] = typer.Option(None, "--reword-with", help="provider:model that rewords every claim, so a model cannot pass by matching the paper's exact sentence. Use a different model from the ones you test."),
    reuse_claims: Optional[Path] = typer.Option(None, "--reuse-claims", help="A verify_results.json from an earlier run on the same paper: reuse its claims (reworded ones too) so a new model is compared on identical claims."),
    out: Path = typer.Option(Path("./verify-out"), "--out", help="Directory for verify_results.json and verify_report.md."),
) -> None:
    """Which model checks claims against a paper best, and how steady is it?

    The paper is its own answer key: real sentences are the true claims, and each has a false
    twin made by changing a number, a negation or a word. Models never see the labels.
    """
    try:
        seed_value = validate_seed(new_seed() if seed is None else seed)
        specs = list(dict.fromkeys(model))
        for spec in specs:
            parse_spec(spec)
        if reword_with:
            parse_spec(reword_with)
        if reword_with and reuse_claims:
            raise ValueError("--reuse-claims already holds the claims as they were reworded; drop --reword-with.")
        text, truncated = truncate_at_sentence(strip_references(load_paper(paper)), max_chars)
        if reuse_claims:
            claims, claim_style = load_claims(reuse_claims, fingerprint(text))
            if claim_style is None:
                claim_style = {"source": "reused"}
        else:
            claims, claim_style = generate_claims(text, n_claims, seed_value), None
    except (PaperError, ProviderError, ReuseError, ValueError) as exc:
        raise _fail(str(exc)) from None
    if not claims:
        raise _fail("No usable claims could be built from this paper (it needs plain sentences with a number, "
                    "a negatable verb or a comparison word).")
    if len(claims) < 2 * n_claims:
        typer.echo(f"Note: only {len(claims) // 2} claim pairs could be built (asked for {n_claims}).")
    writer_calls = len(claims) if reword_with else 0
    total_calls = len(specs) * len(claims) * k_runs + writer_calls
    typer.echo(f"Paper: {paper.name} ({len(text)} characters{', truncated' if truncated else ''})")
    typer.echo(f"Claims: {len(claims)} ({len(claims) // 2} true, {len(claims) // 2} false) x {k_runs} runs x {len(specs)} model(s)")
    if reword_with:
        typer.echo(f"Claim-writing calls: {writer_calls} with {reword_with} (each claim is reworded once).")
    if reuse_claims:
        typer.echo(f"Claims: reused from {reuse_claims.name}.")
    typer.echo(f"Model calls: {total_calls}. No automatic retries: a failed call is not repeated.")
    if price_per_call is None:
        typer.echo("Estimated cost: UNKNOWN (no --price-per-call given).")
    else:
        typer.echo(f"Estimated cost: {total_calls * price_per_call:.4f} USD ({total_calls} calls x {price_per_call} USD, your estimate; not a bill).")
    typer.echo("Privacy: the paper text and every claim are sent to: " + ", ".join(sorted({s.split(':')[0] for s in specs})) + ".")
    if reword_with:
        typer.echo(f"Privacy: the claim sentences (not the whole paper) are also sent to the claim writer: {reword_with.split(':')[0]}.")
    if estimate:
        typer.echo("--estimate: nothing was run; no model calls were made.")
        return
    if price_per_call is None and not accept_unknown_cost:
        raise _fail("The cost is unknown. Pass --price-per-call (0 on a free tier) or --accept-unknown-cost.")
    try:
        providers = [make_provider(spec, min_gap) for spec in specs]
        writer = make_provider(reword_with, min_gap) if reword_with else None
    except ProviderError as exc:
        raise _fail(str(exc)) from None
    except Exception as exc:  # an SDK refusing to start; its message may hold credentials
        raise _fail(f"A model client could not be created ({type(exc).__name__}). Is its API key set?") from None

    if not yes and not typer.confirm(f"Make up to {total_calls} model calls?", default=False):
        raise _fail("Not approved; nothing was run.")

    if writer is not None:
        typer.echo(f"\nRewording claims with {writer.spec}")
        try:
            claims, claim_style = reword_claims(
                writer, claims, progress=lambda done, total: typer.echo(f"  claim {done}/{total}\r", nl=False))
        except Exception as exc:  # never keep the message: it can hold model output
            raise _fail(f"The claim-writer model failed ({error_label(exc)}); no model was tested.") from None
        typer.echo(f"Reworded {claim_style['reworded']} of {len(claims)} claims; "
                   f"{claim_style['kept_plain']} kept their plain wording {claim_style['rejected'] or ''}".rstrip())
        if claim_style["reworded"] == 0:
            raise _fail("None of the rewrites passed the checks, so the claims are unchanged; no model was tested.")

    runs = []
    for provider in providers:
        typer.echo(f"\n{provider.spec}")
        runs.append(run_model(
            provider, text, claims, k_runs,
            progress=lambda done, total: typer.echo(f"  claim {done}/{total}\r", nl=False),
        ))
    typer.echo("")

    results = build_results(paper.name, text, truncated, seed_value, k_runs, claims, claim_style, runs)
    models = results["models"]
    try:
        out.mkdir(parents=True, exist_ok=True)
        _write_atomic(out / RESULTS_FILENAME, json.dumps(results, indent=2) + "\n")
        if results["status"] != "failed":
            _write_atomic(out / REPORT_FILENAME, report_mod.render(results))
    except OSError as exc:
        raise _fail(f"Could not write results ({type(exc).__name__}).") from None

    for m in sorted(models, key=lambda m: -(m["metrics"]["majority_accuracy"] or 0)):
        x = m["metrics"]
        note = "" if m["status"] == "completed" else f"  [{m['status']}: {m['error']['type']} at {m['error']['at']}]"
        typer.echo(f"{m['spec']}: accuracy {report_mod.pct(x['majority_accuracy'])}, "
                   f"flip rate {report_mod.pct(x['flip_rate'])}, false support {report_mod.pct(x['false_support_rate'])}{note}")
    typer.echo(f"Results written to {out / RESULTS_FILENAME}")
    if results["status"] != "failed":
        typer.echo(f"Report written to {out / REPORT_FILENAME}")
    if results["status"] == "failed":
        raise typer.Exit(code=1)


def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on. Keep 127.0.0.1 to use it on this machine only."),
    port: int = typer.Option(8765, "--port", min=1, max=65535, help="Port to listen on."),
    hosted: bool = typer.Option(False, "--hosted", help="Public deployment: every visitor must paste their own API key, and the server's own keys are never used."),
) -> None:
    """Open the comparison as a web page (same engine as 'verify')."""
    from evalharness.claimcheck.web import serve as make_server

    if host not in ("127.0.0.1", "localhost", "::1") and not hosted:
        raise _fail("Listening beyond this machine needs --hosted, so that visitors bring their own API keys.")
    try:
        server = make_server(host, port, hosted)
    except OSError as exc:
        raise _fail(f"Could not listen on {host}:{port} ({type(exc).__name__}).") from None
    typer.echo(f"EvalGuard Verify: http://{host}:{port}/   (Ctrl+C to stop)")
    typer.echo("Keys pasted into the page are held in memory for the run and never saved or logged.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("\nStopped.")
    finally:
        server.server_close()
