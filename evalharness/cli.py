"""CLI entry point.

Two commands:
  - calibrate: computes noise floor for an evaluator and writes calibration.json
  - run: runs the full reliability harness against a set of answers and emits a report

Both support --demo to skip API keys entirely.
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
from evalharness.evaluators import get_evaluator
from evalharness.experiment import (
    CalibrationIncompatible,
    build_experiment_config,
    derive_seed,
    new_seed,
    printable,
)
from evalharness.fixtures.loader import load_demo_answers, load_answers_from_dir
from evalharness.metrics import (
    TARGET_RECALL,
    SkippedVariant,
    invariance_rate,
    noop_reason,
    regression_precision_at_recall,
)
from evalharness.perturbations import ALL_PERTURBATIONS
from evalharness.report import emit_markdown, format_percent
from evalharness.report_html import emit_html
from evalharness.results import ExecutionInfo, build_results, error_record_from_exception, root_cause_type
from evalharness.results_io import (
    RESULTS_FILENAME,
    PreviousResultsKept,
    previous_results_status,
    save_results,
)
from evalharness.types import EvalResult, PerturbationResult


DEFAULT_K_RUNS = 5
REPORT_FILENAME = "reliability_report.md"
HTML_FILENAME = "reliability_report.html"

# Locals are never shown in tracebacks: a frame can hold answer text, model output or
# credentials. (Ordinary exceptions never reach Typer anyway; see _handle_errors.)
app = typer.Typer(
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="EvalHarness — measure AI answer-evaluator reliability.",
)
console = Console()
err_console = Console(stderr=True)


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


def _prepare_calibration(
    *,
    path: Path,
    recalibrate: bool,
    evaluator: str,
    ev,
    reference_answers,
    k_runs: Optional[int],
    seed: int,
    seed_explicit: bool,
) -> tuple[Calibration, int, Literal["computed", "loaded"]]:
    """Reuse the calibration at ``path`` only if it provably matches this run; otherwise
    compute one. An existing file is replaced only with --recalibrate.

    The compatibility check is metadata-only: no evaluator is called until it passes.
    Returns the calibration, how many evaluator calls computing it took (0 if it was
    loaded) and whether it was ``"computed"`` or ``"loaded"``.
    """
    if path.exists() and not recalibrate:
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
        return cal, 0, "loaded"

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
    return cal, calibration_evaluator.calls, "computed"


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
    evaluator: str = typer.Option("fixture", help="Evaluator name (fixture / superkalam)."),
    demo: bool = typer.Option(False, "--demo", help="Use bundled demo fixtures (implies evaluator=fixture)."),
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
    answers = load_demo_answers()
    if n_answers is not None:
        if len(answers) < n_answers:
            console.print(f"[yellow]Warning:[/yellow] only {len(answers)} answers available; using all.")
        answers = answers[:n_answers]
    cal = _calibrate_safely(ev, answers, k_runs=k_runs, seed=seed)
    _echo_calibration(cal)
    _save_calibration(cal, out, recalibrate)
    console.print(f"[green]✓[/green] calibration saved to {out}")


@app.command()
@_handle_errors
def run(
    evaluator: str = typer.Option("fixture", help="Evaluator name."),
    demo: bool = typer.Option(False, "--demo", help="Use bundled demo fixtures."),
    answers: Optional[Path] = typer.Option(None, help="Directory of .txt answer files (one answer per file)."),
    report: Path = typer.Option(Path("./out"), help="Directory to write reliability_report.md, reliability_report.html and results.json into."),
    calibration_path: Path = typer.Option(Path("./calibration.json"), help="Calibration file to reuse (if compatible) or create."),
    k_runs: Optional[int] = typer.Option(None, min=2, help="Runs per reference answer. Computing: default 5. Reusing: omit to use the calibration's K; a different value is a mismatch."),
    seed: Optional[int] = typer.Option(None, "--seed", min=0, help="Seed for reproducible runs (random if omitted). If given, also checked against the calibration's recorded seed."),
    recalibrate: bool = typer.Option(False, "--recalibrate", help="Replace an existing calibration file with a fresh one."),
) -> None:
    """Run the full reliability harness end-to-end.

    Steps:
      1. Load reference answers (from --answers dir, or demo fixtures)
      2. Reuse the calibration if it provably matches (evaluator, K, answers); compute
         one if none exists; refuse to overwrite one unless --recalibrate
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
    use_demo = demo or answers is None
    reference_answers = load_demo_answers() if use_demo else load_answers_from_dir(answers)

    console.print(f"[bold]Loaded {len(reference_answers)} reference answers.[/bold]")

    # Setup checks come first, before any evaluator call: an existing results.json that is
    # not a previous results file must stop the run now, not after it has been paid for.
    results_path = report / RESULTS_FILENAME
    previous_status = previous_results_status(results_path)

    cal, calibration_calls, calibration_source = _prepare_calibration(
        path=calibration_path,
        recalibrate=recalibrate,
        evaluator=evaluator,
        ev=ev,
        reference_answers=reference_answers,
        k_runs=k_runs,
        seed=seed,
        seed_explicit=seed_explicit,
    )

    _echo_calibration(cal)

    # From here a valid experiment exists (compatible calibration, loaded dataset), so a
    # failure is recorded in results.json instead of vanishing.
    experiment = build_experiment_config(ev, reference_answers, cal.k_runs_per_answer, seed)
    scored = _score_everything(ev, reference_answers, seed)

    def results_for(invariance, regression):
        return build_results(
            experiment=experiment,
            seed=seed,
            seed_explicit=seed_explicit,
            dataset_source="demo" if use_demo else "directory",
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
            ),
            perturbations=ALL_PERTURBATIONS,
        )

    if scored.failure is not None:
        _report_failure(scored, n_variants=len(reference_answers) * len(ALL_PERTURBATIONS),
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


def _score_everything(ev: _CountingEvaluator, reference_answers, seed: int) -> _Scored:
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
        for pert in ALL_PERTURBATIONS:
            try:
                perturbed = pert.apply(a, seed=derive_seed(seed, "perturbation", a.id, pert.name))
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
