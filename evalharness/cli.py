"""CLI entry point.

Two commands:
  - calibrate: computes noise floor for an evaluator and writes calibration.json
  - run: runs the full reliability harness against a set of answers and emits a report

Both support --demo to run the bundled local fixture with no API key. An evaluator that
may call an external service is run only after its call count and cost estimate are shown
and approved (see _approve).
"""
from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evalharness.calibration import (
    Calibration,
    EvaluatorFailed,
    InvalidEvaluatorOutput,
    calibrate as _calibrate,
    evaluate_checked,
)
from evalharness.cost import CallPlan, estimate_cost, plan_calls, requires_approval
from evalharness.evaluators import get_evaluator
from evalharness.experiment import (
    CalibrationIncompatible,
    build_experiment_config,
    derive_seed,
    new_seed,
    printable,
)
from evalharness.fixtures.loader import load_answers_from_dir, load_dataset_from_dir, load_demo_answers
from evalharness.metrics import (
    TARGET_RECALL,
    SkippedVariant,
    invariance_rate,
    noop_reason,
    regression_precision_at_recall,
)
from evalharness.perturbations import ALL_PERTURBATIONS, get_perturbation
from evalharness.report import emit_markdown, format_percent
from evalharness.report_html import emit_html
from evalharness.results import CostRecord, ExecutionInfo, build_results, error_record_from_exception, root_cause_type
from evalharness.results_io import (
    RESULTS_FILENAME,
    PreviousResultsKept,
    previous_results_status,
    save_results,
)
from evalharness.types import CostEstimate, EvalResult, PerturbationResult
from evalharness.variants import build_variant


DEFAULT_K_RUNS = 5
REPORT_FILENAME = "reliability_report.md"
HTML_FILENAME = "reliability_report.html"

# Locals are never shown in tracebacks: a frame can hold answer text, model output or
# credentials. (Ordinary exceptions never reach Typer anyway; see _handle_errors.)
app = typer.Typer(
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="EvalGuard (evalharness) — test how reliable your LLM evaluator is: repeat-run noise, "
    "sensitivity to harmless rewrites, and detection of real damage. Reliability is not correctness.",
)
console = Console()
err_console = Console(stderr=True)

from evalharness.claimcheck.cli import serve as _serve, verify as _verify  # noqa: E402

app.command("verify")(_verify)
app.command("serve")(_serve)


def _handle_errors(fn):
    """Turn expected failures (bad input, bad files, evaluator errors) into a one-line
    message and exit code 1 instead of a traceback."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except typer.Exit:  # subclass of RuntimeError: must pass through untouched
            raise
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            # Messages here are setup errors (a bad path, an unknown evaluator, an
            # incompatible calibration). Evaluator failures never arrive as these: their
            # messages can hold model output, so they are reported by _exit_safely.
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            err_console.print(f"[bold red]Error:[/bold red] {escape(str(message))}")
            raise typer.Exit(code=1) from exc
        except Exception as exc:  # anything unexpected: type only, never a traceback with locals
            err_console.print(
                f"[bold red]Error:[/bold red] unexpected {escape(root_cause_type(exc))}. "
                "Exception details are withheld because they can contain model output or credentials."
            )
            raise typer.Exit(code=1) from exc

    return wrapper


class _CountingEvaluator:
    """An evaluator that counts the ``evaluate`` calls made through it.

    A call is counted when it *starts*, so one that raises, or returns output that
    fails validation, is still counted: it reached the evaluator (and, for a live
    evaluator, was billed). Everything else (name, identity, seedable) is delegated.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0
        self.last_answer_id: Optional[str] = None  # the answer of the most recent call

    @property
    def name(self) -> str:
        return self._inner.name

    def evaluate(self, answer):
        self.calls += 1
        self.last_answer_id = answer.id
        return self._inner.evaluate(answer)

    def __getattr__(self, attr: str):
        return getattr(self._inner, attr)


def _exit_safely(exc: Exception, stage: str, ev: Optional[_CountingEvaluator] = None) -> typer.Exit:
    """The exit for a failure whose message may hold model output or credentials.

    Prints the stage, a category, the root exception type and (if known) the answer
    id: never the message. The exception stays chained, so ``raise _exit_safely(...)``
    keeps it as ``__cause__`` (via ``from``) without anything printing it.
    """
    category = "evaluator_raised" if isinstance(exc, EvaluatorFailed) else "invalid_evaluator_output"
    where = ""
    if ev is not None and ev.last_answer_id is not None:
        where = f" for reference '{escape(printable(ev.last_answer_id))}'"
    err_console.print(
        f"[bold red]Error:[/bold red] {stage} failed ({category}: {escape(root_cause_type(exc))}){where}. "
        "Exception details are withheld because they can contain model output or credentials."
    )
    return typer.Exit(code=1)


def _calibrate_safely(ev: _CountingEvaluator, answers, *, k_runs: int, seed: int) -> Calibration:
    """``calibrate`` with evaluator failures reported by ``_exit_safely``. Anything else it
    raises (a bad k, duplicate ids, an identity problem) has a safe, useful message."""
    try:
        return _calibrate(ev, answers, k_runs=k_runs, seed=seed)
    except (EvaluatorFailed, InvalidEvaluatorOutput) as exc:
        raise _exit_safely(exc, "calibration", ev) from exc


def _resolve_seed(seed: Optional[int]) -> int:
    """The user's seed, or a fresh random one that is printed so the run can be replayed."""
    if seed is not None:
        return seed
    seed = new_seed()
    console.print(f"[cyan]Using random seed {seed}[/cyan] (pass --seed {seed} to reproduce this run).")
    return seed


def _calibration_evaluator(evaluator: str, seed: int):
    return get_evaluator(evaluator, seed=derive_seed(seed, "evaluator", "calibration"))


def _require_overwrite_permission(path: Path, recalibrate: bool) -> None:
    """Never replace an existing calibration file without explicit --recalibrate."""
    if path.exists() and not recalibrate:
        raise ValueError(
            f"Calibration file '{path}' already exists and was not modified. "
            "Pass --recalibrate to replace it."
        )


def _save_calibration(cal: Calibration, path: Path, recalibrate: bool) -> None:
    """Save without replacing anything that appeared since the earlier existence check."""
    try:
        cal.save(path, overwrite=recalibrate)
    except FileExistsError as exc:
        raise ValueError(
            f"Calibration file '{path}' was created by another process while this one was "
            "running and was not modified. Pass --recalibrate to replace it."
        ) from exc


def _load_existing_calibration(
    *,
    path: Path,
    recalibrate: bool,
    ev,
    reference_answers,
    k_runs: Optional[int],
    seed: int,
    seed_explicit: bool,
) -> Optional[Calibration]:
    """The calibration at ``path`` if it exists, is not being replaced and provably matches
    this run; ``None`` if a new one must be computed. A mismatch is an error, never a
    silent recompute. The check is metadata-only: no evaluator is called."""
    if not path.exists() or recalibrate:
        return None
    try:
        cal = Calibration.load(path)
    except ValueError as exc:
        raise ValueError(f"{exc}\nThe file was not modified. Pass --recalibrate to replace it.") from exc
    # An omitted --k-runs inherits the calibration's K instead of causing a mismatch.
    requested = build_experiment_config(
        ev, reference_answers, k_runs if k_runs is not None else cal.k_runs_per_answer, seed
    )
    try:
        # Seeds are compared only if the user passed --seed; a generated seed never is.
        cal.ensure_compatible(requested, compare_seed=seed_explicit)
    except CalibrationIncompatible as exc:
        raise ValueError(f"{exc}\n  The file was not modified. Pass --recalibrate to replace it.") from exc
    console.print(f"[cyan]Using existing calibration[/cyan] from {path} (compatible with this run).")
    return cal


def _compute_calibration(
    *,
    path: Path,
    recalibrate: bool,
    evaluator: str,
    reference_answers,
    k_runs: Optional[int],
    seed: int,
) -> tuple[Calibration, int]:
    """Run the noise-floor experiment and save it. Returns it and how many evaluator calls
    it took. An existing file is replaced only with --recalibrate."""
    if path.exists():
        console.print(f"[yellow]--recalibrate:[/yellow] replacing the calibration at {path}.")
    else:
        console.print("[cyan]No calibration found — running noise-floor experiment now.[/cyan]")
    calibration_evaluator = _CountingEvaluator(_calibration_evaluator(evaluator, seed))
    cal = _calibrate_safely(
        calibration_evaluator,
        reference_answers,
        k_runs=k_runs if k_runs is not None else DEFAULT_K_RUNS,
        seed=seed,
    )
    _save_calibration(cal, path, recalibrate)
    return cal, calibration_evaluator.calls


def _approve(ev, plan: CallPlan, *, yes: bool, estimate_only: bool,
             accept_unknown_cost: bool = False) -> CostRecord:
    """Show the run plan and cost estimate; return only once the run is approved.

    An evaluator that declares ``makes_external_calls = False`` needs no approval. Any
    other evaluator may be billed, so the user must confirm (or pass ``--yes``) before a
    single call is made. ``--estimate`` shows the plan and stops with exit code 0. A
    declined or unanswerable prompt exits with code 1 and makes no calls.

    A billable evaluator that gives no cost estimate is refused outright: unknown is not
    free, and neither a "y" nor ``--yes`` accepts an unknown cost. Only the separate,
    explicit ``--accept-unknown-cost`` does, and that is recorded in the results.
    """
    external = requires_approval(ev)
    estimate = estimate_cost(ev, plan.total)
    if estimate is None and not external:
        estimate = CostEstimate(amount=0.0, currency="USD",
                                basis="the evaluator declares it makes no external calls")
    console.print("[bold]Run plan[/bold]")
    parts = []
    if plan.calibration:
        parts.append(f"calibration {plan.calibration}")
    parts += [f"reference scoring {plan.reference_scoring}", f"variant scoring {plan.variant_scoring}"]
    console.print(f"  Evaluator calls: [bold]{plan.total}[/bold] ({', '.join(parts)}). "
                  "No automatic retries: a failed call is not repeated.")
    if plan.calibration == 0:
        console.print("  Calibration: reusing the compatible calibration file (no calls).")
    if plan.no_op_variants:
        console.print(f"  {plan.no_op_variants} variant(s) would be identical to their original "
                      "and are not scored.")
    if plan.unplannable_variants:
        console.print(f"  [yellow]{plan.unplannable_variants} variant(s) could not be planned "
                      "(a perturbation raised); the run will report it.[/yellow]")
    if not external:
        console.print("  External calls: none (the evaluator declares makes_external_calls = False).")
    if estimate is not None:
        console.print(f"  Estimated cost: [bold]{estimate.amount:.4f} {escape(estimate.currency)}[/bold] "
                      f"— {escape(estimate.basis)}")
        if external:
            console.print("  This is the evaluator's own estimate, made before the run; it is not a bill.")
    elif external:
        console.print("  Estimated cost: [yellow]unknown[/yellow] — the evaluator gave no estimate "
                      "(add estimate_cost to it). Unknown is not free.")
    unknown = external and estimate is None
    record = dict(
        planned_calls=plan.total,
        makes_external_calls=external,
        unknown_cost_accepted=unknown and accept_unknown_cost,
        **({} if estimate is None else dict(
            estimated_amount=estimate.amount, currency=estimate.currency, basis=estimate.basis)),
    )
    if estimate_only:
        console.print("[cyan]--estimate:[/cyan] nothing was run; no evaluator calls were made.")
        raise typer.Exit(code=0)
    if not external:
        return CostRecord(approval="not_required", **record)
    if unknown and not accept_unknown_cost:
        console.print("[bold red]Refused:[/bold red] this evaluator may make billable calls and gave no "
                      "cost estimate, so the cost is unknown. No evaluator calls were made. Add "
                      "estimate_cost to the evaluator, or pass --accept-unknown-cost to run anyway "
                      "(in addition to confirming, or --yes).")
        raise typer.Exit(code=1)
    if unknown:
        console.print("  [yellow]Proceeding with an UNKNOWN cost (--accept-unknown-cost).[/yellow]")
    if yes:
        console.print("  Approved by --yes.")
        return CostRecord(approval="confirmed_by_flag", **record)
    try:
        approved = typer.confirm(f"Make up to {plan.total} evaluator calls?", default=False)
    except (typer.Abort, EOFError):
        approved = False
    if not approved:
        console.print("[yellow]Not approved.[/yellow] No evaluator calls were made. Use --yes to "
                      "approve non-interactively.")
        raise typer.Exit(code=1)
    return CostRecord(approval="confirmed", **record)


def _dataset(demo: bool, answers: Optional[Path], dataset: Optional[Path]):
    """Load the reference answers and say where they came from: ``(answers, source)``."""
    chosen = [name for name, given in (("--demo", demo), ("--answers", answers is not None),
                                       ("--dataset", dataset is not None)) if given]
    if len(chosen) > 1:
        raise ValueError(f"Choose one dataset source; got {' and '.join(chosen)}.")
    if dataset is not None:
        return load_dataset_from_dir(dataset), "directory"
    if answers is not None:
        return load_answers_from_dir(answers), "directory"
    return load_demo_answers(), "demo"


def _select_perturbations(names: Optional[str]) -> list:
    """The perturbations to run: every registered one, or those named (comma-separated)."""
    if names is None:
        return list(ALL_PERTURBATIONS)
    wanted = [n.strip() for n in names.split(",")]
    if not all(wanted) or len(set(wanted)) != len(wanted):
        raise ValueError("--perturbations needs distinct, non-empty names separated by commas.")
    return [get_perturbation(n) for n in wanted]  # an unknown name raises KeyError


def _echo_calibration(cal: Calibration) -> None:
    table = Table(title=f"Noise floor for {escape(printable(cal.evaluator_name))} "
                        f"(N={cal.n_reference_answers}, K={cal.k_runs_per_answer})")
    table.add_column("Criterion")
    table.add_column("σ (noise)")
    table.add_column("ε (3σ tolerance)")
    for c, sigma in cal.sigma_per_criterion.items():
        table.add_row(c, f"{sigma:.3f}", f"{cal.epsilon_per_criterion[c]:.3f}")
    console.print(table)


@app.command()
@_handle_errors
def calibrate(
    evaluator: str = typer.Option("fixture", help="'fixture' or your own evaluator as module:ClassName (see README)."),
    demo: bool = typer.Option(False, "--demo", help="Use bundled demo fixtures (implies evaluator=fixture)."),
    dataset: Optional[Path] = typer.Option(None, "--dataset", help="Directory containing items.jsonl (default: the bundled demo answers)."),
    yes: bool = typer.Option(False, "--yes", help="Approve the displayed call count and cost estimate without asking."),
    accept_unknown_cost: bool = typer.Option(False, "--accept-unknown-cost", help="Allow a billable evaluator that gives no cost estimate to run. Without it such a run is refused."),
    out: Path = typer.Option(Path("./calibration.json"), help="Where to persist the calibration."),
    k_runs: int = typer.Option(DEFAULT_K_RUNS, min=2, help="Runs per reference answer (default 5, minimum 2)."),
    n_answers: Optional[int] = typer.Option(None, min=1, help="Reference answers to use (default: all bundled answers, minimum 1)."),
    seed: Optional[int] = typer.Option(None, "--seed", min=0, help="Seed for reproducible runs (random if omitted)."),
    recalibrate: bool = typer.Option(False, "--recalibrate", help="Replace --out if it already exists."),
) -> None:
    """Run the noise-floor experiment for an evaluator."""
    if demo:
        evaluator = "fixture"
    _require_overwrite_permission(out, recalibrate)
    seed = _resolve_seed(seed)
    ev = _CountingEvaluator(_calibration_evaluator(evaluator, seed))
    answers, _ = _dataset(False, None, dataset)
    if n_answers is not None:
        if len(answers) < n_answers:
            console.print(f"[yellow]Warning:[/yellow] only {len(answers)} answers available; using all.")
        answers = answers[:n_answers]
    _approve(ev, CallPlan(len(answers) * k_runs, 0, 0, 0, 0), yes=yes, estimate_only=False,
             accept_unknown_cost=accept_unknown_cost)
    cal = _calibrate_safely(ev, answers, k_runs=k_runs, seed=seed)
    _echo_calibration(cal)
    _save_calibration(cal, out, recalibrate)
    console.print(f"[green]✓[/green] calibration saved to {out}")


@app.command()
@_handle_errors
def run(
    evaluator: str = typer.Option("fixture", help="'fixture' or your own evaluator as module:ClassName (see README)."),
    demo: bool = typer.Option(False, "--demo", help="Use bundled demo fixtures."),
    dataset: Optional[Path] = typer.Option(None, "--dataset", help="Directory containing items.jsonl: id, answer and optional question and reference_answer per line."),
    answers: Optional[Path] = typer.Option(None, help="Legacy: directory of .txt answer files (one answer per file)."),
    perturbations: Optional[str] = typer.Option(None, "--perturbations", help="Comma-separated perturbations to run (default: all four: paraphrase, typo_injection, dropped_clause, injected_false_fact)."),
    estimate: bool = typer.Option(False, "--estimate", help="Show the call count and cost estimate, then stop. Makes no evaluator calls."),
    yes: bool = typer.Option(False, "--yes", help="Approve the displayed call count and cost estimate without asking."),
    accept_unknown_cost: bool = typer.Option(False, "--accept-unknown-cost", help="Allow a billable evaluator that gives no cost estimate to run. Without it such a run is refused."),
    report: Path = typer.Option(Path("./out"), help="Directory to write reliability_report.md, reliability_report.html and results.json into."),
    calibration_path: Path = typer.Option(Path("./calibration.json"), help="Calibration file to reuse (if compatible) or create."),
    k_runs: Optional[int] = typer.Option(None, min=2, help="Runs per reference answer. Computing: default 5. Reusing: omit to use the calibration's K; a different value is a mismatch."),
    seed: Optional[int] = typer.Option(None, "--seed", min=0, help="Seed for reproducible runs (random if omitted). If given, also checked against the calibration's recorded seed."),
    recalibrate: bool = typer.Option(False, "--recalibrate", help="Replace an existing calibration file with a fresh one."),
) -> None:
    """Run the full reliability harness end-to-end.

    Steps:
      1. Load reference answers (--dataset, legacy --answers, or the demo fixtures)
      2. Reuse the calibration if it provably matches (evaluator, K, answers); compute
         one if none exists; refuse to overwrite one unless --recalibrate
      2b. Show the evaluator-call count and cost estimate and get approval (an evaluator
         that may reach an external service is never run without it)
      3. Score every reference answer once
      4. Apply every registered perturbation to every reference answer
      5. Score every perturbed variant
      6. Compute headline metrics, write results.json, and emit the Markdown and
         HTML reports (a failure after step 2 writes a partial results.json and no reports)
    """
    if demo:
        evaluator = "fixture"
    started = time.monotonic()
    seed_explicit = seed is not None  # before _resolve_seed replaces it with a number
    seed = _resolve_seed(seed)
    # Separate evaluators per phase: computing calibration must not change run-phase scores.
    ev = _CountingEvaluator(get_evaluator(evaluator, seed=derive_seed(seed, "evaluator", "run")))
    selected = _select_perturbations(perturbations)
    reference_answers, dataset_source = _dataset(demo, answers, dataset)

    console.print(f"[bold]Loaded {len(reference_answers)} reference answers.[/bold]")

    # Setup checks come first, before any evaluator call: an existing results.json that is
    # not a previous results file must stop the run now, not after it has been paid for.
    results_path = report / RESULTS_FILENAME
    previous_status = previous_results_status(results_path)

    cal = _load_existing_calibration(
        path=calibration_path,
        recalibrate=recalibrate,
        ev=ev,
        reference_answers=reference_answers,
        k_runs=k_runs,
        seed=seed,
        seed_explicit=seed_explicit,
    )
    plan = plan_calls(
        reference_answers,
        selected,
        calibration_runs=None if cal is not None else (k_runs if k_runs is not None else DEFAULT_K_RUNS),
        seed=seed,
    )
    cost = _approve(ev, plan, yes=yes, estimate_only=estimate, accept_unknown_cost=accept_unknown_cost)  # no evaluator call happens before this
    if cal is not None:
        calibration_calls, calibration_source = 0, "loaded"
    else:
        cal, calibration_calls = _compute_calibration(
            path=calibration_path,
            recalibrate=recalibrate,
            evaluator=evaluator,
            reference_answers=reference_answers,
            k_runs=k_runs,
            seed=seed,
        )
        calibration_source = "computed"

    _echo_calibration(cal)

    # From here a valid experiment exists (compatible calibration, loaded dataset), so a
    # failure is recorded in results.json instead of vanishing.
    experiment = build_experiment_config(ev, reference_answers, cal.k_runs_per_answer, seed)
    scored = _score_everything(ev, reference_answers, seed, selected)

    def results_for(invariance, regression):
        return build_results(
            experiment=experiment,
            seed=seed,
            seed_explicit=seed_explicit,
            dataset_source=dataset_source,
            calibration=cal,
            references=reference_answers,
            reference_evals=scored.reference_evals,
            results=scored.results,
            skipped=scored.skipped,
            errors=scored.errors,
            invariance=invariance,
            regression=regression,
            execution=ExecutionInfo(
                generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                duration_seconds=round(time.monotonic() - started, 3),
                calibration_source=calibration_source,
                evaluator_calls={
                    "calibration": calibration_calls,
                    "reference_scoring": scored.reference_calls,
                    "variant_scoring": scored.variant_calls,
                },
                cost=cost,
            ),
            perturbations=selected,
        )

    if scored.failure is not None:
        _report_failure(scored, n_variants=len(reference_answers) * len(selected),
                        build=lambda: results_for(None, None), path=results_path)
        raise typer.Exit(code=1) from scored.failure  # exit code 1; the message is not printed

    all_results, skipped = scored.results, scored.skipped
    console.print(f"[bold]Scored {len(all_results)} perturbed variants.[/bold]")
    if skipped:
        console.print(
            f"[yellow]Skipped {len(skipped)} no-op variants[/yellow] "
            "(output identical to the original); excluded from all metrics."
        )

    # Split preserving vs mutating.
    from evalharness.types import ExpectedEffect
    preserving = [r for r in all_results if r.perturbed.expected_effect == ExpectedEffect.PRESERVE]

    inv = invariance_rate(preserving, cal)
    reg = regression_precision_at_recall(all_results, target_recall=TARGET_RECALL)
    n_mutating = reg.true_positives + reg.false_negatives

    console.print(f"Variants scored: {inv.total} meaning-preserving, {n_mutating} meaning-changing; "
                  f"{len(skipped)} skipped.")
    if inv.total == 0:
        console.print("[bold yellow]Invariance rate: n/a[/bold yellow] "
                      "(no usable meaning-preserving variants)")
    else:
        console.print(f"[bold green]Invariance rate:[/bold green] {format_percent(inv.rate)} "
                      f"({inv.within_tolerance}/{inv.total})")
    if n_mutating == 0:
        console.print(f"[bold yellow]Regression precision @ recall={TARGET_RECALL:.2f}: n/a[/bold yellow] "
                      "(no usable meaning-changing variants, so recall is undefined)")
    else:
        if reg.achieved_target:
            console.print(f"[bold green]Regression precision @ recall={TARGET_RECALL:.2f}:[/bold green] "
                          f"{format_percent(reg.precision_at_operating_point)}")
        else:
            console.print(f"[bold yellow]Regression recall = {TARGET_RECALL:.2f} NOT achieved.[/bold yellow] "
                          f"Max recall = {reg.achieved_recall:.2f}, precision there = "
                          f"{format_percent(reg.precision_at_operating_point)}")
        console.print(f"TP={reg.true_positives}  FP={reg.false_positives}  FN={reg.false_negatives}")

    report.mkdir(parents=True, exist_ok=True)
    # Results first: results.json is the record of the run, and the Markdown report is
    # produced from the same objects. If it cannot be written, no report is written either.
    if previous_status is not None:
        console.print(f"[yellow]Replacing the previous results[/yellow] at {results_path} "
                      f"(its status was {previous_status}).")
    final = results_for(inv, reg)
    save_results(final, results_path)
    console.print(f"[green]✓[/green] results written to {results_path} (status: completed)")
    md_path = report / REPORT_FILENAME
    try:
        emit_markdown(md_path, final)  # rendered from the record just saved
    except Exception as exc:
        # The experiment completed and results.json is already saved, so it stays as it is.
        err_console.print(
            f"[bold red]Error:[/bold red] results.json was written ({results_path}, status: completed) "
            f"but the Markdown report could not be generated ({escape(root_cause_type(exc))}). "
            "Exception details are withheld."
        )
        raise typer.Exit(code=1) from exc
    console.print(f"[green]✓[/green] report written to {md_path}")
    html_path = report / HTML_FILENAME
    try:
        emit_html(html_path, final)  # the same record again: JSON, Markdown and HTML agree
    except Exception as exc:
        # results.json and the Markdown report are already saved and stay as they are.
        err_console.print(
            f"[bold red]Error:[/bold red] results.json ({results_path}, status: completed) and the Markdown "
            f"report were written but the HTML report could not be generated ({escape(root_cause_type(exc))}). "
            "Exception details are withheld."
        )
        raise typer.Exit(code=1) from exc
    console.print(f"[green]✓[/green] HTML report written to {html_path}")


@dataclass
class _Scored:
    """What scoring got through, and how it ended."""

    reference_evals: dict[str, EvalResult] = field(default_factory=dict)
    results: list[PerturbationResult] = field(default_factory=list)
    skipped: list[SkippedVariant] = field(default_factory=list)
    errors: list = field(default_factory=list)
    failure: Optional[Exception] = None  # the exception that stopped the run, if any
    reference_calls: int = 0  # evaluator calls started while scoring references
    variant_calls: int = 0  # ... while scoring variants


def _score_everything(ev: _CountingEvaluator, reference_answers, seed: int, perturbations=ALL_PERTURBATIONS) -> _Scored:
    """Score every reference answer once, then every perturbed variant that changed.

    Fail-fast, as before: the first failure stops the run. It is recorded as a safe
    ``ErrorRecord`` (stage, category, exception type and ids - never the message) and
    the work completed so far is kept; the exception itself is returned for the caller to
    re-raise. No-op variants are recorded, not scored or counted.
    """
    out = _Scored()
    start = ev.calls

    def failed(exc: Exception, **where) -> _Scored:
        out.errors.append(error_record_from_exception(exc, **where))
        out.failure = exc
        return out

    for a in reference_answers:
        try:
            out.reference_evals[a.id] = evaluate_checked(ev, a, context="scoring the reference answer")
        except Exception as exc:
            out.reference_calls = ev.calls - start
            return failed(exc, stage="reference_scoring", reference_id=a.id)
    out.reference_calls = ev.calls - start

    variants_start = ev.calls
    for a in reference_answers:
        for pert in perturbations:
            try:
                perturbed = build_variant(a, pert, seed)
                reason = noop_reason(a, perturbed)
            except Exception as exc:
                out.variant_calls = ev.calls - variants_start
                return failed(exc, stage="perturbation_apply", reference_id=a.id, perturbation=pert.name)
            if reason is not None:
                out.skipped.append(SkippedVariant(a.id, perturbed.perturbation_name, reason))
                continue
            try:
                perturbed_eval = evaluate_checked(
                    ev, perturbed.answer, context=f"perturbation '{perturbed.perturbation_name}'"
                )
                out.results.append(PerturbationResult(
                    reference=a,
                    reference_eval=out.reference_evals[a.id],
                    perturbed=perturbed,
                    perturbed_eval=perturbed_eval,
                ))
            except Exception as exc:
                out.variant_calls = ev.calls - variants_start
                return failed(exc, stage="variant_scoring", reference_id=a.id, perturbation=pert.name)
    out.variant_calls = ev.calls - variants_start
    return out


def _report_failure(scored: _Scored, *, n_variants: int, build, path: Path) -> None:
    """Say how the run failed and write its partial results. Never hides the failure.

    The console line uses only the safe error record (stage, category, exception type,
    ids). A completed results file already at ``path`` is kept (``PreviousResultsKept``). If
    the partial results are saved next to an older Markdown report, say that the report is
    stale; the report itself is never touched.
    Building and saving the partial record is best effort: the run already failed, so a
    problem there is reported by exception type only and the original error is the one
    the user sees.
    """
    error = scored.errors[0]
    where = f" for reference '{escape(printable(error.reference_id))}'" if error.reference_id else ""
    if error.perturbation:
        where += f", perturbation '{escape(printable(error.perturbation))}'"
    console.print(
        f"[bold red]Experiment failed[/bold red] during {error.stage} ({error.category}: "
        f"{error.type}){where}; {len(scored.results)} of {n_variants} variants were scored. "
        "Exception details are withheld because they can contain model output or credentials."
    )
    try:
        failed_results = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_results(failed_results, path)
    except PreviousResultsKept as kept:
        console.print(f"[yellow]{kept}[/yellow]")
        return
    except Exception as exc:
        console.print(f"[yellow]Partial results were not saved ({type(exc).__name__}).[/yellow]")
        return
    console.print(f"[yellow]Partial results written to {path} (status: failed).[/yellow]")
    for name in (REPORT_FILENAME, HTML_FILENAME):
        if (path.parent / name).exists():  # left as it was: never deleted, renamed or rewritten
            console.print(f"[yellow]Existing {name} is from an earlier run and was not updated; "
                          "see results.json (status: failed).[/yellow]")


if __name__ == "__main__":
    app()
