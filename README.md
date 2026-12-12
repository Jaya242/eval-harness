# EvalHarness — LLM Judge Reliability Auditor

EvalHarness is an open-source command-line harness for measuring how reliable an AI answer-evaluator ("LLM judge") is. It does not grade answers itself. It runs *around* an evaluator and reports whether that evaluator's scores can be trusted.

## Overview

Teams increasingly use LLMs to score free-text answers: essays, exam responses, support replies. A judge is only useful if its scores mean something, and that is rarely checked. EvalHarness measures three failure modes:

| Problem | Question it answers |
|---|---|
| **Evaluator noise** | If I score the *identical* answer several times, how much does the score move on its own? |
| **Inconsistency under harmless changes** | If I paraphrase an answer or add realistic typos without changing its meaning, does the score stay within the noise floor? |
| **Missed degradation** | If I drop an analytical clause or corrupt a fact, does the score move in the expected direction, by enough to be flagged? |

Without the noise floor you cannot tell "the evaluator noticed something" from "the evaluator is just stochastic". Without separating *meaning-preserving* from *meaning-changing* perturbations, one aggregate number can hide a real regression behind an unrelated improvement. EvalHarness keeps those groups separate.

The bundled rubric has four criteria, each scored 0–10: `understanding`, `structure`, `facts`, `depth`. It is modelled on SuperKalam's public UPSC Mains evaluation, and the bundled demo answers are UPSC-style.

## Key capabilities

- **Noise-floor calibration**: repeated, unperturbed evaluations produce a per-criterion σ and tolerance ε = 3σ.
- **Repeated evaluator scoring**: every reference answer is scored K times (default 5) during calibration.
- **Four perturbation strategies**: two meaning-preserving (`paraphrase`, `typo_injection`) and two meaning-changing (`dropped_clause`, `injected_false_fact`).
- **Invariance measurement**: the share of meaning-preserving variants whose scores stay within ε on every criterion.
- **Regression detection**: precision at recall ≥ 0.9, with TP / FP / FN counts. If 0.9 recall can't be reached, the report says so and gives the best achievable recall instead.
- **Per-criterion drift analysis**: mean absolute score change per perturbation and criterion.
- **Markdown reliability report**: headline numbers, noise floor, per-perturbation breakdown, drift table and top failure modes.

## How it works

`evalharness run` executes this pipeline:

```
Load answers → Calibrate evaluator → Score original answers
   → Generate perturbed variants → Score variants
   → Calculate metrics → Write report
```

1. **Load answers** — the 12 bundled demo answers, or a directory of `.txt` files (one answer per file, filename stem = answer id).
2. **Calibrate** — if `calibration.json` exists *and* was made for the same evaluator name, it is loaded. Otherwise the noise-floor experiment runs now and the result is saved.
3. **Score originals** — each reference answer is scored once.
4. **Perturb** — every registered perturbation is applied to every reference answer (12 answers × 4 perturbations = 48 variants in demo mode).
5. **Score variants** — each variant goes through the same evaluator.
6. **Metrics** — invariance rate over the preserving variants; regression precision/recall over all variants (preserving variants act as negatives).
7. **Report** — written to `<report dir>/reliability_report.md`.

Every perturbation carries an expected effect: `PRESERVE` (score should stay within ε) or `MUTATE` (score should move in a stated direction on a stated criterion). The metrics use those tags as ground truth.

## Architecture

```
evalharness/
├── cli.py            Typer CLI: `calibrate` and `run` commands
├── __main__.py       enables `python -m evalharness`
├── types.py          Pydantic models: Answer, EvalResult, CriterionScore,
│                     PerturbedAnswer, PerturbationResult, ExpectedEffect,
│                     and ALL_CRITERIA
├── protocols.py      `Evaluator` and `Perturbation` interfaces
├── calibration.py    noise-floor experiment; `Calibration` model with save/load
├── metrics.py        invariance rate, regression precision @ recall,
│                     per-criterion drift
├── report.py         Markdown report writer
├── evaluators/
│   ├── fixture.py    `FixtureEvaluator`: offline, no API key, noisy by design
│   └── superkalam.py `SuperKalamEvaluator`: Claude API adapter (needs ANTHROPIC_API_KEY)
├── perturbations/    one module per perturbation + `registry.py`
├── rubrics/          the 4-criterion rubric text (`SUPERKALAM_4CRIT`)
└── fixtures/         `loader.py`: bundled demo answers and `.txt` directory loader
tests/                pytest suite (calibration, metrics, perturbations)
examples/             a bundled sample report
```

**Evaluators**
- `fixture` — a deterministic text-feature scorer (length, discourse markers, paragraph structure, numeric density) plus unseeded Gaussian noise. It has deliberate flaws so the demo report shows real failure modes. Needs no network.
- `superkalam` — asks Claude to score an answer on the four criteria and parses a JSON reply. It is a stand-in for a production SuperKalam endpoint (it does not call one) and fails at construction if `ANTHROPIC_API_KEY` is unset, rather than silently falling back to fixtures.

**Perturbations** (all rule-based and reproducible given a seed; none is LLM-backed)

| Name | Effect | What it does |
|---|---|---|
| `paraphrase` | preserve | Deterministic synonym substitution |
| `typo_injection` | preserve | Replaces ~2% of letters with a QWERTY-adjacent key |
| `dropped_clause` | mutate → `depth` ↓ | Removes the first sentence containing a discourse marker (falls back to the last sentence) |
| `injected_false_fact` | mutate → `facts` ↓ | Alters the first year, percentage or integer in the answer |

New evaluators and perturbations plug in through the `Evaluator` and `Perturbation` protocols; perturbations are registered in `perturbations/registry.py` and evaluators in `evaluators/__init__.py`.

## Installation

Requires Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`pip install -e .` installs the runtime dependencies (`anthropic`, `pydantic`, `rich`, `typer`) and the `evalharness` command. The `[dev]` extra adds `pytest`.

## Quick start

No API key is needed for demo mode.

```bash
evalharness --help                         # list commands
evalharness calibrate --demo               # noise-floor experiment; writes ./calibration.json
evalharness run --demo --report ./out      # full pipeline; writes ./out/reliability_report.md
```

`python -m evalharness ...` works as well. Open the report with any Markdown viewer, for example `open ./out/reliability_report.md` on macOS.

For the live evaluator, set `ANTHROPIC_API_KEY` and pass `--evaluator superkalam` instead of `--demo`. This makes many API calls: each calibration answer is scored K times, plus one score per original and per variant.

## Configuration

### `evalharness calibrate`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | Evaluator to calibrate: `fixture` or `superkalam` |
| `--demo` | off | Use the fixture evaluator (overrides `--evaluator`) |
| `--out` | `./calibration.json` | Where to save the calibration |
| `--k-runs` | `5` | Runs per reference answer (must be ≥ 2) |
| `--n-answers` | `10` | Number of bundled reference answers to use |

### `evalharness run`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | Evaluator to audit: `fixture` or `superkalam` |
| `--demo` | off | Use the fixture evaluator and the bundled demo answers |
| `--answers` | none | Directory of `.txt` answers (one per file); ignored if `--demo` is set |
| `--report` | `./out` | Directory for `reliability_report.md` |
| `--calibration-path` | `./calibration.json` | Calibration file to load, or to create if missing |
| `--k-runs` | `5` | Runs per answer if a calibration has to be computed |

The target recall (0.9) is a constant in `metrics.py`, not a CLI option.

## Understanding the metrics

**σ (sigma): the noise floor.** Each reference answer is scored K times with no changes. For each criterion, the sample standard deviation (n−1) of those K scores is computed per answer, then averaged across answers.

**ε (epsilon) = 3 × σ.** The per-criterion tolerance. A score change under a meaning-preserving perturbation that stays within ε is indistinguishable from noise and is not counted as a failure.

**Invariance rate.** Of the meaning-preserving variants, the fraction where *every* criterion's absolute score change is ≤ ε. Higher is better. With no preserving variants the rate is undefined and reported as NaN rather than 0% or 100%.

**Regression signal.** For a meaning-changing variant, how far the score moved in the expected direction on the target criterion (for example, how much `facts` dropped under `injected_false_fact`), floored at 0. For a meaning-preserving variant, the largest score drop on any criterion.

**Flagging, TP, FP, FN.** A variant is *flagged* when its signal is > 0 and ≥ a threshold. Variants with equal signals are always flagged together.
- **TP**: a meaning-changing variant that was flagged (a regression correctly caught).
- **FP**: a meaning-preserving variant that was flagged (a false alarm).
- **FN**: a meaning-changing variant that was not flagged (a missed regression).

**Recall** = TP / (TP + FN). **Precision** = TP / (TP + FP), reported as 0 when nothing is flagged.

**Operating point.** EvalHarness sweeps the threshold and reports the one with the *smallest* recall that still meets the 0.9 target, which gives the best precision among qualifying points. If no threshold reaches 0.9, the report marks the target **unachieved** and shows the maximum achievable recall and the precision there. It never reports a recall below target as if it met it. TP, FP, FN, precision, recall and the "missed" list are all computed from the variants actually flagged at the reported threshold.

**Per-criterion drift.** For each perturbation and criterion, the mean absolute score change. It shows *where* an evaluator is sensitive.

## Example output

> **Illustrative only.** These numbers are made up to show the format. They are not benchmark results. Real runs vary (see Limitations).

```
Loaded 12 reference answers.
        Noise floor for fixture (N=12, K=5)
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ Criterion     ┃ σ (noise) ┃ ε (3σ tolerance) ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ understanding │ 0.250     │ 0.750            │
│ structure     │ 0.250     │ 0.750            │
│ facts         │ 0.300     │ 0.900            │
│ depth         │ 0.300     │ 0.900            │
└───────────────┴───────────┴──────────────────┘
Ran 48 perturbation × evaluation pairs.
Invariance rate: 75.0% (18/24)
Regression precision @ recall=0.90: 78.6%
✓ report written to out/reliability_report.md
```

If 0.9 recall cannot be reached, the `Regression precision` line is replaced by a warning that gives the maximum recall achieved and the precision at that point. The report's headline section then says the target was "unachieved on this test set".

### Bundled example report

[`examples/superkalam_12/reliability_report.md`](examples/superkalam_12/reliability_report.md) is a real report generated by the current code with the `fixture` evaluator on the 12 bundled demo answers. It shows:

- **Invariance rate:** 66.7% (16/24 meaning-preserving variants within ε on every criterion).
- **Regression detection:** the 0.90 recall target was **not achieved**. Maximum achievable recall was 54.2% (13 of 24 meaning-changing variants), with 39.4% precision at that operating point. The other 11 meaning-changing variants produced no score drop in the expected direction, so no threshold could catch them.

> **This is one stochastic run of the fixture evaluator.** It is not a reproducible benchmark, and it says nothing about any production evaluator. Rerunning the demo gives different numbers (see Limitations). Use the report to see the format and how to read it, not as a reference score.

The generated `reliability_report.md` contains: headline numbers, the noise-floor table, per-perturbation invariance and flag rates, the per-criterion drift table, and up to five ranked failure modes, each with a reference-versus-perturbed score table.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

The suite covers calibration input validation and methodology, invariance and regression metrics (including ties, empty input and unachievable recall), and the perturbations. At the time of writing it is 57 tests, all passing. Tests use synthetic scores, so no API key or network is needed.

## Limitations and future development

### Current limitations

- **Demo runs are not reproducible.** `FixtureEvaluator` adds Gaussian noise from an unseeded random salt, and the CLI derives perturbation seeds from Python's `hash()` of the answer id, which changes between processes. Consecutive `run --demo` runs give different numbers; there is no `--seed` option. Treat demo output as a demonstration, not a benchmark.
- **Small samples.** Demo mode has 12 answers, so 24 preserving and 24 meaning-changing variants. No confidence intervals are computed, so small differences are not statistically meaningful.
- **Calibration CLI scope.** `calibrate` only uses the bundled demo answers (`--n-answers` selects how many); it has no `--answers` option. `run` loads a saved calibration whenever the evaluator name matches, without checking K or the answer set it was made with. Delete `calibration.json` to force recalibration.
- **Fixed perturbation set.** `run` always applies all four perturbations; there is no CLI option to select them. They are English-oriented heuristics: synonym substitution, a marker-word list for clauses, and numeric edits for false facts.
- **Single target recall.** The 0.9 target is hard-coded, and all shipped meaning-changing perturbations expect a score *decrease*.
- **Live evaluator.** `SuperKalamEvaluator` uses a Claude model set in code as a stand-in for a SuperKalam endpoint. It requires `ANTHROPIC_API_KEY`, makes real API calls, and has no retry or rate-limit handling.
- **Output.** Results are written as Markdown (plus `calibration.json`). There is no JSON or HTML export of the metrics.
- **Empty preserving set.** The CLI and report format the invariance rate as a percentage, so an undefined (NaN) rate would print as `nan%`.

### Not implemented (ideas, not commitments)

These are directions suggested by the limitations above. None exists in the code today.

- A `--seed` option and a seeded fixture evaluator for reproducible runs.
- Choosing perturbations from the CLI, and additional perturbation types.
- Calibration on user-supplied answers, and a check that a saved calibration matches the current K and answer set.
- Confidence intervals on the headline metrics.
- Machine-readable (JSON) result export.
- An adapter for a production evaluator endpoint.

## License

Apache-2.0. See [LICENSE](LICENSE).
