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
- **Validated evaluator output**: every evaluator call, during calibration and during the main run, goes through one shared check. Malformed output stops the run with an error that names the evaluator, answer and run, instead of corrupting the metrics.
- **Four perturbation strategies**: two meaning-preserving (`paraphrase`, `typo_injection`) and two meaning-changing (`dropped_clause`, `injected_false_fact`).
- **No-op detection**: a variant whose text is identical to the original, or that reports an identity fallback, is skipped before scoring, excluded from both metrics, and listed in the report.
- **Invariance measurement**: the share of meaning-preserving variants whose scores stay within ε on every criterion.
- **Regression detection**: precision at recall ≥ 0.9, with TP / FP / FN counts. If 0.9 recall can't be reached, the report says so and gives the best achievable recall instead.
- **Per-criterion drift analysis**: mean absolute score change per perturbation and criterion.
- **Markdown reliability report**: headline numbers, variant counts and the operating point (TP / FP / FN), noise floor, per-perturbation breakdown, drift table, skipped variants and top failure modes.

## How it works

`evalharness run` executes this pipeline:

```
Load answers → Calibrate evaluator → Score original answers
   → Generate perturbed variants → Score variants
   → Calculate metrics → Write report
```

1. **Load answers** — the 12 bundled demo answers, or a directory of `.txt` files (one answer per file, filename stem = answer id). Files must be non-empty UTF-8.
2. **Calibrate** — if `calibration.json` exists *and* was made for the same evaluator name, it is loaded and validated. Otherwise the noise-floor experiment runs now and the result is saved.
3. **Score originals** — each reference answer is scored once.
4. **Perturb and screen** — every registered perturbation is applied to every reference answer (12 answers × 4 perturbations = 48 candidate variants in demo mode). Variants that did not actually change the answer are skipped (see below).
5. **Score variants** — each remaining variant goes through the same evaluator.
6. **Metrics** — invariance rate over the preserving variants; regression precision/recall over all scored variants (preserving variants act as negatives).
7. **Report** — written to `<report dir>/reliability_report.md`.

Every perturbation carries an expected effect: `PRESERVE` (score should stay within ε) or `MUTATE` (score should move in a stated direction on a stated criterion). The metrics use those tags as ground truth. A `MUTATE` tag must name a target criterion and a direction; a `PRESERVE` tag must have neither, and invalid combinations are rejected when the object is created.

### Evaluator output validation

Evaluators are the thing under test, so their output is never trusted. Both `calibrate` and `run` call the evaluator through one function, `evaluate_checked` in `calibration.py`, which verifies that:

- the return value is an `EvalResult` whose `answer_id` matches the answer that was scored;
- there is exactly one score for each of `understanding`, `structure`, `facts` and `depth` — none missing, duplicated or unexpected;
- every score is a finite number between 0 and 10.

A violation raises an error that names the evaluator, the answer id and where it happened (for example `run 3 of 5` during calibration, or the perturbation name during the main run). If the evaluator itself raises (a network error, say), that is also reported with the same context and the original exception attached. In the CLI, either case ends the run with an `Error:` line and exit code 1. A failed run does not produce a report, and failed calls are not retried.

### No-op detection and skipped variants

A perturbation can fail to change anything: `injected_false_fact` finds no number to alter, `dropped_clause` gets a one-sentence answer, or a synonym or typo pass happens to leave the text alone. Scoring such a variant measures evaluator noise only. As a meaning-changing variant it would be counted as a missed regression; as a meaning-preserving one it would pass the invariance check for free.

So before scoring, each variant is checked. It is a no-op if its text equals the reference text, or if the perturbation marked it with `identity_fallback` metadata (that marker wins when both apply). No-op variants are not scored (which also saves evaluator calls), are excluded from the invariance and regression metrics, and are listed in the report's **Skipped variants** table with a reason and a count. They are never dropped silently. The 12 bundled demo answers normally produce no skipped variants; short answers, answers without numbers, or answers with a single sentence do.

## Architecture

```
evalharness/
├── cli.py            Typer CLI: `calibrate` and `run` commands
├── __main__.py       enables `python -m evalharness`
├── types.py          Pydantic models: Answer, EvalResult, CriterionScore,
│                     PerturbedAnswer (validates MUTATE/PRESERVE tags),
│                     PerturbationResult, ExpectedEffect, and ALL_CRITERIA
├── protocols.py      `Evaluator` and `Perturbation` interfaces
├── calibration.py    noise-floor experiment; validated `Calibration` model with
│                     save/load; `evaluate_checked`, the shared check on evaluator output
├── metrics.py        invariance rate, regression precision @ recall,
│                     per-criterion drift, no-op detection (`noop_reason`)
├── report.py         Markdown report writer
├── evaluators/
│   ├── fixture.py    `FixtureEvaluator`: offline, no API key, noisy by design
│   └── superkalam.py `SuperKalamEvaluator`: Claude API adapter (needs ANTHROPIC_API_KEY)
├── perturbations/    one module per perturbation + `registry.py`
├── rubrics/          the 4-criterion rubric text (`SUPERKALAM_4CRIT`)
└── fixtures/         `loader.py`: bundled demo answers and `.txt` directory loader
tests/                pytest suite (calibration, metrics, types, perturbations,
                      evaluators, loader, report, CLI)
examples/             a bundled sample report
```

**Evaluators**
- `fixture` — a deterministic text-feature scorer (length, discourse markers, paragraph structure, numeric density) plus unseeded Gaussian noise. It has deliberate flaws so the demo report shows real failure modes. Needs no network.
- `superkalam` — asks Claude to score an answer on the four criteria and parses a JSON reply. It is a stand-in for a production SuperKalam endpoint (it does not call one) and fails at construction if `ANTHROPIC_API_KEY` is unset, rather than silently falling back to fixtures. It rejects (never clips) null, non-numeric, non-finite and out-of-range scores, so a model answering on the wrong scale is an error, not a quiet 10/10.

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
| `--k-runs` | `5` | Runs per reference answer (minimum 2) |
| `--n-answers` | `10` | Number of bundled reference answers to use (minimum 1) |

### `evalharness run`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | Evaluator to audit: `fixture` or `superkalam` |
| `--demo` | off | Use the fixture evaluator and the bundled demo answers |
| `--answers` | none | Directory of `.txt` answers (one per file); ignored if `--demo` is set |
| `--report` | `./out` | Directory for `reliability_report.md` |
| `--calibration-path` | `./calibration.json` | Calibration file to load, or to create if missing |
| `--k-runs` | `5` | Runs per answer if a calibration has to be computed (minimum 2) |

The target recall (0.9) is a constant in `metrics.py`, not a CLI option.

**Errors and exit codes.** A value below a minimum (`--k-runs 1`, `--n-answers 0` or negative) is rejected as a usage error with exit code 2 before anything runs. Other expected failures (an empty, missing, blank or non-UTF-8 answer file, a corrupt or invalid `calibration.json`, an unknown evaluator, a missing `ANTHROPIC_API_KEY`, malformed evaluator output, an evaluator exception) print a one-line `Error:` message and exit with code 1, without a traceback.

## Understanding the metrics

**σ (sigma): the noise floor.** Each reference answer is scored K times with no changes. For each criterion, the sample standard deviation (n−1) of those K scores is computed per answer, then averaged across answers. Reference answer ids must be unique.

**ε (epsilon) = 3 × σ.** The per-criterion tolerance. A score change under a meaning-preserving perturbation that stays within ε is indistinguishable from noise and is not counted as a failure. A saved or hand-edited calibration is validated on load (all four criteria present, finite non-negative values, ε = 3σ within floating-point tolerance, N ≥ 1, K ≥ 2). If every ε is 0 (the evaluator returned identical scores on every repeat, so it may be deterministic or cached), a warning is raised, because any score change would then count as a violation and the invariance rate is not meaningful.

**Invariance rate.** Of the meaning-preserving variants, the fraction where *every* criterion's absolute score change is ≤ ε. Higher is better. With no preserving variants the rate is undefined: it is NaN in code and shown as `n/a` in the CLI and report, rather than 0% or 100%.

**Regression signal.** For a meaning-changing variant, how far the score moved in the expected direction on the target criterion (for example, how much `facts` dropped under `injected_false_fact`), floored at 0. For a meaning-preserving variant, the largest score drop on any criterion.

**Flagging, TP, FP, FN.** A variant is *flagged* when its signal is > 0 and ≥ a threshold. Variants with equal signals are always flagged together. Scores are rounded to 2 decimals, so equal drops can differ in the last bits of a float (`1.0 − 0.70` versus `1.12 − 0.82`); signals, and the comparison against ε, are therefore rounded to 9 decimals so that mathematically equal values tie and a change exactly equal to ε counts as within tolerance.
- **TP**: a meaning-changing variant that was flagged (a regression correctly caught).
- **FP**: a meaning-preserving variant that was flagged (a false alarm).
- **FN**: a meaning-changing variant that was not flagged (a missed regression).

**Recall** = TP / (TP + FN). **Precision** = TP / (TP + FP), reported as 0 when nothing is flagged.

**Operating point.** EvalHarness sweeps the threshold and reports the one with the *smallest* recall that still meets the 0.9 target, which gives the best precision among qualifying points. If no threshold reaches 0.9, the report marks the target **unachieved** and shows the maximum achievable recall and the precision there. It never reports a recall below target as if it met it. TP, FP, FN, precision, recall and the "missed" list are all computed from the variants actually flagged at the reported threshold.

**Variant identity.** Each (reference answer, perturbation) pair must appear exactly once, because that is what the pipeline produces: one variant per answer per registered perturbation. The metric functions raise an error on a repeated pair instead of counting it twice. Records are never silently deduplicated. Several variants of the same perturbation per answer (for example, multiple seeds) are not supported.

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
Scored 48 perturbed variants.
Variants scored: 24 meaning-preserving, 24 meaning-changing; 0 skipped.
Invariance rate: 75.0% (18/24)
Regression precision @ recall=0.90: 78.6%
TP=22  FP=6  FN=2
✓ report written to out/reliability_report.md
```

If 0.9 recall cannot be reached, the `Regression precision` line is replaced by a warning that gives the maximum recall achieved and the precision at that point. The report's headline section then says the target was "unachieved on this test set". If there are no usable meaning-preserving or meaning-changing variants, the corresponding line reads `n/a` instead of a number.

### Bundled example report

[`examples/superkalam_12/reliability_report.md`](examples/superkalam_12/reliability_report.md) is a real report generated by the current code with the `fixture` evaluator on the 12 bundled demo answers, using a fresh temporary calibration (12 answers × 5 runs). It shows:

- **Invariance rate:** 70.8% (17/24 meaning-preserving variants within ε on every criterion).
- **Regression detection:** the 0.90 recall target was **not achieved**. Maximum achievable recall was 41.7% (10 of 24 meaning-changing variants flagged), with 32.3% precision at that operating point: TP = 10, FP = 21, FN = 14. The 14 missed variants produced no score drop in the expected direction, so no threshold could catch them.
- **Skipped variants:** none (24 + 24 = 48 variants scored). The demo answers do not trigger no-op detection.

> **This is one stochastic run of the fixture evaluator.** It is not a reproducible benchmark, and it says nothing about any production evaluator. Rerunning the demo gives different numbers (see Limitations). A short note at the top of the file, added by hand after generation, says the same; the rest of the file is unedited tool output. Use it to see the format and how to read it, not as a reference score.

The generated `reliability_report.md` contains, in order:

1. **Headline numbers**: invariance rate, and regression precision at recall 0.90 with TP / FP / FN (or the "unachieved" explanation, or `n/a`).
2. **Variants and operating point**: preserving, mutating and skipped variant counts; the chosen threshold with TP, FP, FN, precision and recall.
3. **Noise floor**: σ and ε per criterion.
4. **Per-perturbation breakdown**: invariance rate per preserving perturbation and flag rate per mutating one.
5. **Per-criterion drift**: mean absolute score change per perturbation and criterion.
6. **Skipped variants**: a table of perturbation, reason and count, or a note that none were skipped.
7. **Top failure modes**: up to five ranked failures, each with a reference-versus-perturbed score table.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

The suite covers calibration validation and methodology, the shared evaluator-output check, metric edge cases (float-noise ties, the ε boundary, empty and degenerate inputs, unachievable recall, duplicate records), perturbation tag validation, no-op detection, live-evaluator response parsing, the loader, report content, and CLI input handling and error messages. At the time of writing it is 182 tests, all passing, and it also passes with `python -m pytest -W error::UserWarning`. Tests use synthetic scores, the fixture evaluator and stubbed evaluators, so no API key or network is needed. The live Claude call itself is not exercised.

## Limitations and future development

### Current limitations

- **Demo runs are not reproducible.** `FixtureEvaluator` adds Gaussian noise from an unseeded random salt, and the CLI derives perturbation seeds from Python's `hash()` of the answer id, which changes between processes. Consecutive `run --demo` runs give different numbers; there is no `--seed` option. Treat demo output as a demonstration, not a benchmark.
- **Small samples.** Demo mode has 12 answers, so 24 preserving and 24 meaning-changing variants. No confidence intervals are computed, so small differences are not statistically meaningful.
- **Calibration CLI scope.** `calibrate` only uses the bundled demo answers (`--n-answers` selects how many); it has no `--answers` option. `run` loads a saved calibration whenever the evaluator name matches and the file validates, without checking K or the answer set it was made with. Delete `calibration.json` to force recalibration.
- **Late failure on an unwritable calibration path.** If `--calibration-path` cannot be written, `run` reports a clean error, but only after the noise-floor experiment has already run.
- **Fixed perturbation set.** `run` always applies all four perturbations; there is no CLI option to select them. They are English-oriented heuristics: synonym substitution, a marker-word list for clauses, and numeric edits for false facts.
- **One variant per answer per perturbation.** Variants are identified by (reference answer id, perturbation name), and repeats are rejected. Multiple seeds of the same perturbation on one answer are not supported.
- **No-op detection is text-based.** A variant counts as a no-op only if its text is identical to the original or the perturbation tagged it with `identity_fallback`. A trivial change (for example, extra whitespace) counts as a real change.
- **Single target recall.** The 0.9 target is hard-coded, and all shipped meaning-changing perturbations expect a score *decrease*.
- **Live evaluator.** `SuperKalamEvaluator` uses a Claude model set in code as a stand-in for a SuperKalam endpoint. It requires `ANTHROPIC_API_KEY` and makes real API calls. There is **no retry, back-off or rate-limit handling**: one API error, or one invalid response (for example an out-of-range score), ends the run with an error, with no partial report and no way to resume.
- **Output.** Results are written as Markdown (plus `calibration.json`). There is no JSON or HTML export of the metrics.

### Not implemented (ideas, not commitments)

These are directions suggested by the limitations above. None exists in the code today.

- A `--seed` option and a seeded fixture evaluator for reproducible runs.
- Retry with back-off for the live evaluator, and resuming or saving partial results after a failure.
- Choosing perturbations from the CLI, and additional perturbation types.
- Calibration on user-supplied answers, and a check that a saved calibration matches the current K and answer set.
- Support for several variants of one perturbation per answer.
- Confidence intervals on the headline metrics.
- Machine-readable (JSON) result export.
- An adapter for a production evaluator endpoint.

## License

Apache-2.0. See [LICENSE](LICENSE).
