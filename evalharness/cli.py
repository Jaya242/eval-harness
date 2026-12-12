"""CLI entry point.

Two commands:
  - calibrate: computes noise floor for an evaluator and writes calibration.json
  - run: runs the full reliability harness against a set of answers and emits a report

Both support --demo to skip API keys entirely.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evalharness.calibration import Calibration, calibrate as _calibrate, evaluate_checked
from evalharness.evaluators import get_evaluator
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
from evalharness.types import PerturbationResult


app = typer.Typer(add_completion=False, help="EvalHarness — measure AI answer-evaluator reliability.")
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
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            err_console.print(f"[bold red]Error:[/bold red] {escape(str(message))}")
            raise typer.Exit(code=1) from exc

    return wrapper


def _echo_calibration(cal: Calibration) -> None:
    table = Table(title=f"Noise floor for {cal.evaluator_name} "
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
    k_runs: int = typer.Option(5, min=2, help="Runs per reference answer (default 5, minimum 2)."),
    n_answers: int = typer.Option(10, min=1, help="Reference answers to use (default 10, minimum 1)."),
) -> None:
    """Run the noise-floor experiment for an evaluator."""
    if demo:
        evaluator = "fixture"
    ev = get_evaluator(evaluator)
    answers = load_demo_answers()[:n_answers] if demo else load_demo_answers()[:n_answers]
    if len(answers) < n_answers:
        console.print(f"[yellow]Warning:[/yellow] only {len(answers)} answers available; using all.")
    cal = _calibrate(ev, answers, k_runs=k_runs)
    _echo_calibration(cal)
    cal.save(out)
    console.print(f"[green]✓[/green] calibration saved to {out}")


@app.command()
@_handle_errors
def run(
    evaluator: str = typer.Option("fixture", help="Evaluator name."),
    demo: bool = typer.Option(False, "--demo", help="Use bundled demo fixtures."),
    answers: Optional[Path] = typer.Option(None, help="Directory of .txt answer files (one answer per file)."),
    report: Path = typer.Option(Path("./out"), help="Directory to write reliability_report.md into."),
    calibration_path: Path = typer.Option(Path("./calibration.json"), help="Path to calibration.json."),
    k_runs: int = typer.Option(5, min=2, help="Runs per reference answer during calibration if none exists (minimum 2)."),
) -> None:
    """Run the full reliability harness end-to-end.

    Steps:
      1. Load reference answers (from --answers dir, or demo fixtures)
      2. Ensure calibration exists (compute it now if not)
      3. Score every reference answer once
      4. Apply every registered perturbation to every reference answer
      5. Score every perturbed variant
      6. Compute headline metrics + emit Markdown report
    """
    if demo:
        evaluator = "fixture"
    ev = get_evaluator(evaluator)
    reference_answers = load_demo_answers() if (demo or answers is None) else load_answers_from_dir(answers)

    console.print(f"[bold]Loaded {len(reference_answers)} reference answers.[/bold]")

    # Calibration: load or compute.
    if calibration_path.exists():
        cal = Calibration.load(calibration_path)
        if cal.evaluator_name != ev.name:
            console.print(
                f"[yellow]Warning:[/yellow] calibration at {calibration_path} is for "
                f"'{cal.evaluator_name}' but running '{ev.name}'. Recalibrating."
            )
            cal = _calibrate(ev, reference_answers, k_runs=k_runs)
            cal.save(calibration_path)
    else:
        console.print("[cyan]No calibration found — running noise-floor experiment now.[/cyan]")
        cal = _calibrate(ev, reference_answers, k_runs=k_runs)
        cal.save(calibration_path)

    _echo_calibration(cal)

    # Score every reference answer once.
    reference_evals = {
        a.id: evaluate_checked(ev, a, context="scoring the reference answer")
        for a in reference_answers
    }

    # Apply every perturbation to every answer; score each variant that actually
    # changed the answer. No-op variants are recorded, not scored or counted.
    all_results: list[PerturbationResult] = []
    skipped: list[SkippedVariant] = []
    for a in reference_answers:
        for pert in ALL_PERTURBATIONS:
            perturbed = pert.apply(a, seed=hash(a.id) & 0xFFFF)
            reason = noop_reason(a, perturbed)
            if reason is not None:
                skipped.append(SkippedVariant(a.id, perturbed.perturbation_name, reason))
                continue
            perturbed_eval = evaluate_checked(
                ev, perturbed.answer, context=f"perturbation '{perturbed.perturbation_name}'"
            )
            all_results.append(PerturbationResult(
                reference=a,
                reference_eval=reference_evals[a.id],
                perturbed=perturbed,
                perturbed_eval=perturbed_eval,
            ))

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
    md_path = report / "reliability_report.md"
    emit_markdown(md_path, ev.name, cal, all_results, inv, reg, skipped=skipped)
    console.print(f"[green]✓[/green] report written to {md_path}")


if __name__ == "__main__":
    app()
