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
- **Calibration compatibility**: a saved calibration is reused only if it provably matches the run (evaluator, K, answers, criteria and, when `--seed` is given, the seed). A mismatch stops the run and names the differing fields; `--recalibrate` replaces a calibration explicitly.
- **Reproducible runs**: one `--seed` drives the fixture evaluator and every perturbation, so a seeded fixture run repeats exactly. The live evaluator cannot be seeded.
- **Validated evaluator output**: every evaluator call, during calibration and during the main run, goes through one shared check. Malformed output stops the run with an error that names the evaluator, answer and run, instead of corrupting the metrics.
- **Four perturbation strategies**: two meaning-preserving (`paraphrase`, `typo_injection`) and two meaning-changing (`dropped_clause`, `injected_false_fact`).
- **No-op detection**: a variant whose text is identical to the original, or that reports an identity fallback, is skipped before scoring, excluded from both metrics, and listed in the report.
- **Invariance measurement**: the share of meaning-preserving variants whose scores stay within ε on every criterion.
- **Regression detection**: precision at recall ≥ 0.9, with TP / FP / FN counts. If 0.9 recall can't be reached, the report says so and gives the best achievable recall instead.
- **Per-criterion drift analysis**: mean absolute score change per perturbation and criterion.
- **Structured results**: every run writes `results.json`, one validated, versioned record of the run with a content checksum. A failed run writes a partial record with the status `failed`.
- **Markdown reliability report**: headline numbers, how to read them, experiment provenance, variant counts and the operating point (TP / FP / FN), noise floor, per-perturbation breakdown, drift table, skipped variants and top failure modes.
- **HTML reliability report**: the same record as one self-contained page with charts, a drift heatmap and score scatter plots. It has no JavaScript and makes no external request.
- **Agent skill**: `skills/llm-evaluator-reliability-engineer/` lets an AI coding agent run this harness as a guided, approval-gated workflow (see below).

## How it works

`evalharness run` executes this pipeline:

```
Load answers → Calibrate evaluator → Score original answers
   → Generate perturbed variants → Score variants
   → Calculate metrics → Write results.json → Write reports
```

1. **Load answers** — the 12 bundled demo answers, or a directory of `.txt` files (one answer per file, filename stem = answer id). Files must be non-empty UTF-8.
2. **Calibrate** — if the calibration file exists, it is loaded, validated and reused only if it provably matches this run (see *Calibration reuse and compatibility*); an incompatible file stops the run. If it does not exist, the noise-floor experiment runs now and the result is saved. An existing file is never replaced unless you pass `--recalibrate`.
3. **Score originals** — each reference answer is scored once.
4. **Perturb and screen** — every registered perturbation is applied to every reference answer (12 answers × 4 perturbations = 48 candidate variants in demo mode). Variants that did not actually change the answer are skipped (see below).
5. **Score variants** — each remaining variant goes through the same evaluator.
6. **Metrics** — invariance rate over the preserving variants; regression precision/recall over all scored variants (preserving variants act as negatives).
7. **Results and reports** — `<report dir>/results.json` is written first, then `reliability_report.md` and `reliability_report.html`, both rendered from that same record.

Every perturbation carries an expected effect: `PRESERVE` (score should stay within ε) or `MUTATE` (score should move in a stated direction on a stated criterion). The metrics use those tags as ground truth. A `MUTATE` tag must name a target criterion and a direction; a `PRESERVE` tag must have neither, and invalid combinations are rejected when the object is created.

### Evaluator output validation

Evaluators are the thing under test, so their output is never trusted. Both `calibrate` and `run` call the evaluator through one function, `evaluate_checked` in `calibration.py`, which verifies that:

- the return value is an `EvalResult` whose `answer_id` matches the answer that was scored;
- there is exactly one score for each of `understanding`, `structure`, `facts` and `depth` — none missing, duplicated or unexpected;
- every score is a finite number between 0 and 10.

A violation raises an error that names the evaluator, the answer id and where it happened (for example `run 3 of 5` during calibration, or the perturbation name during the main run). If the evaluator itself raises (a network error, say), that is also reported with the same context and the original exception attached. In the CLI, either case ends the run with an error and exit code 1. A failed run writes a partial `results.json` (status `failed`, with a safe error record: stage, category, exception type and ids, never the exception message) and no reports; failed calls are not retried.

### No-op detection and skipped variants

A perturbation can fail to change anything: `injected_false_fact` finds no number to alter, `dropped_clause` gets a one-sentence answer, or a synonym or typo pass happens to leave the text alone. Scoring such a variant measures evaluator noise only. As a meaning-changing variant it would be counted as a missed regression; as a meaning-preserving one it would pass the invariance check for free.

So before scoring, each variant is checked. It is a no-op if its text equals the reference text, or if the perturbation marked it with `identity_fallback` metadata (that marker wins when both apply). No-op variants are not scored (which also saves evaluator calls), are excluded from the invariance and regression metrics, and are listed in the report's **Skipped variants** table with a reason and a count. They are never dropped silently. The 12 bundled demo answers normally produce no skipped variants; short answers, answers without numbers, or answers with a single sentence do.

### Reproducible runs

`--seed` takes an integer of 0 or more. One base seed is expanded, with SHA-256 and one label per purpose, into independent seeds for the evaluator (calibration and run) and for each perturbation of each answer. If you do not pass `--seed`, the CLI picks one, prints it (`pass --seed N to reproduce this run`) and records it. With the same seed, K, answers, evaluator and package version, a `fixture` run reproduces the same results: the same `content_sha256` in `results.json`. The live `superkalam` evaluator calls a remote model and **cannot be seeded**, so a seed does not make a live run repeatable.

### Calibration reuse and compatibility

`--calibration-path` names the calibration file to reuse or create (its parent directory must already exist). A file that exists is reused only if it matches this run on: evaluator name and identity (for the live evaluator: model, prompt hash, rubric hash, max tokens and temperature setting), K, N, a fingerprint of the answers, the criteria, and, only if you pass `--seed`, the seed. Package and Python versions are not compared. The check uses stored metadata and makes no evaluator call. If anything differs, the run stops with an error naming the fields, and the file is not modified. Omit `--k-runs` to inherit the calibration's K. `--recalibrate` replaces the file with a fresh calibration. A file that is not a valid calibration is never overwritten without `--recalibrate`.

### Results and reports

`results.json` is the single record of a run. It holds the status (`completed` or `failed`), the experiment (evaluator and identity, K, N, answer fingerprint), the seed, the rubric, the calibration reference and noise floor, the per-answer and per-variant scores and deltas, the metrics, warnings, safe error records, execution metadata, and a `content_sha256` checksum. It stores no answer or variant text, no paths and no exception messages; reference ids (answer file stems) do appear. The checksum covers the experiment and its results, and deliberately excludes the `execution` block and the `harness_version` and `python_version` fields. It guards against accidental change, not tampering. The file is validated on load and written atomically, and an existing `results.json` is replaced only if it is itself a results file written by this version.

The two reports are renderings of that record and compute no metric of their own. Only a completed run has reports; the Markdown and HTML files in a report directory can therefore be left over from an earlier run when the latest run failed.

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
├── experiment.py     seed derivation, experiment metadata (`ExperimentConfig`),
│                     label rules for evaluator identity, calibration compatibility checks
├── metrics.py        invariance rate, regression precision @ recall,
│                     per-criterion drift, no-op detection (`noop_reason`)
├── results.py        `RunResults`: the validated, versioned record of a run (`results.json`)
├── results_io.py     atomic writing of `results.json` and its overwrite policy
├── report.py         Markdown report writer (reads `RunResults`)
├── report_html.py    self-contained HTML report writer (reads `RunResults`)
├── evaluators/
│   ├── fixture.py    `FixtureEvaluator`: offline, no API key, noisy by design
│   └── superkalam.py `SuperKalamEvaluator`: Claude API adapter (needs ANTHROPIC_API_KEY)
├── perturbations/    one module per perturbation + `registry.py`
├── rubrics/          the 4-criterion rubric text (`SUPERKALAM_4CRIT`)
└── fixtures/         `loader.py`: bundled demo answers and `.txt` directory loader
tests/                pytest suite (calibration and experiment metadata, results and
                      their privacy, metrics, perturbations, evaluators, loader, reports,
                      CLI, reproducibility, the agent skill's scripts); tests/golden/ holds
                      reference reports
examples/             a bundled sample report
skills/               the agent skill `llm-evaluator-reliability-engineer`
```

**Evaluators**
- `fixture` — a deterministic text-feature scorer (length, discourse markers, paragraph structure, numeric density) plus Gaussian noise drawn from the run's seed, so it repeats exactly for a given seed. It has deliberate flaws so the demo report shows real failure modes. Needs no network.
- `superkalam` — asks Claude to score an answer on the four criteria and parses a JSON reply. It is a stand-in for a production SuperKalam endpoint (it does not call one) and fails at construction if `ANTHROPIC_API_KEY` is unset, rather than silently falling back to fixtures. It rejects (never clips) null, non-numeric, non-finite and out-of-range scores, so a model answering on the wrong scale is an error, not a quiet 10/10.

**Perturbations** (all rule-based and reproducible given a seed; none is LLM-backed)

| Name | Effect | What it does |
|---|---|---|
| `paraphrase` | preserve | Deterministic synonym substitution |
| `typo_injection` | preserve | Replaces ~2% of letters with a QWERTY-adjacent key |
| `dropped_clause` | mutate → `depth` ↓ | Removes the first sentence containing a discourse marker (falls back to the last sentence) |
| `injected_false_fact` | mutate → `facts` ↓ | Alters one number: a year if there is one, otherwise a percentage, otherwise an integer |

New evaluators and perturbations plug in through the `Evaluator` and `Perturbation` protocols. There is no automatic discovery: perturbations are registered in `perturbations/registry.py`, and an evaluator needs a branch added by hand to `get_evaluator()` in `evaluators/__init__.py`. An evaluator may also expose an `identity` mapping (what a calibration depends on, such as a model id and prompt hash) and `seedable = True`.

## Installation

Python 3.10 or newer is the declared minimum (`requires-python`); the project has been tested on Python 3.14.7 only. From the repository root:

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
evalharness calibrate --demo --seed 7      # noise-floor experiment; writes ./calibration.json
evalharness run --demo --seed 7 --report ./out
                                           # full pipeline; writes ./out/results.json,
                                           # ./out/reliability_report.md and ./out/reliability_report.html
```

`python -m evalharness ...` works as well, and is the safer form if the `evalharness` command is not on your `PATH`. Open the Markdown report with any Markdown viewer and the HTML report in a browser, for example `open ./out/reliability_report.html` on macOS. By default `run` reads and writes `./calibration.json` and `./out`; pass `--report` and `--calibration-path` to keep each experiment in its own directory (create that directory first: the CLI does not create the calibration file's parent).

For the live evaluator, set `ANTHROPIC_API_KEY` and pass `--evaluator superkalam --answers DIR` instead of `--demo`. This makes many API calls: with N answers and K runs, a new calibration costs N × K calls, plus N for the originals and at most 4 × N for the variants. **If you pass neither `--demo` nor `--answers`, the CLI silently uses the bundled demo answers, even with the live evaluator**, so always pass `--answers` for a live run.

## Configuration

### `evalharness calibrate`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | Evaluator to calibrate: `fixture` or `superkalam` |
| `--demo` | off | Use the fixture evaluator (overrides `--evaluator`) |
| `--out` | `./calibration.json` | Where to save the calibration |
| `--k-runs` | `5` | Runs per reference answer (minimum 2) |
| `--n-answers` | all bundled answers | Number of bundled reference answers to use (minimum 1) |
| `--seed` | random | Seed for a reproducible calibration (0 or more); a random one is printed if omitted |
| `--recalibrate` | off | Replace `--out` if it already exists (otherwise an existing file stops the command) |

### `evalharness run`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | Evaluator to audit: `fixture` or `superkalam` |
| `--demo` | off | Use the fixture evaluator and the bundled demo answers |
| `--answers` | none | Directory of `.txt` answers (one per file); ignored if `--demo` is set |
| `--report` | `./out` | Directory for `results.json`, `reliability_report.md` and `reliability_report.html` (created if missing) |
| `--calibration-path` | `./calibration.json` | Calibration file to reuse if it provably matches, or to create if missing (its parent directory must exist) |
| `--k-runs` | `5` | Runs per answer if a calibration is computed (minimum 2); when reusing one, omit it to inherit the calibration's K |
| `--seed` | random | Seed for a reproducible run (0 or more); if given, it is also checked against the calibration's recorded seed |
| `--recalibrate` | off | Replace an existing calibration file instead of reusing it or stopping on a mismatch |

The target recall (0.9) is a constant in `metrics.py`, not a CLI option.

**Errors and exit codes.** A value below a minimum (`--k-runs 1`, `--n-answers 0` or negative, a negative `--seed`) is rejected as a usage error with exit code 2 before anything runs. Other expected failures (an empty, missing, blank or non-UTF-8 answer file, a corrupt, invalid or incompatible calibration file, a `results.json` in the report directory that is not a results file, an unknown evaluator, a missing `ANTHROPIC_API_KEY`, malformed evaluator output, an evaluator exception) print a one-line error message and exit with code 1, without a traceback. A run that fails after the experiment started also writes a partial `results.json` (status `failed`) and no reports, and never replaces an earlier *completed* `results.json` in the same directory.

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
✓ results written to out/results.json (status: completed)
✓ report written to out/reliability_report.md
✓ HTML report written to out/reliability_report.html
```

If 0.9 recall cannot be reached, the `Regression precision` line is replaced by a warning that gives the maximum recall achieved and the precision at that point. The report's headline section then says the target was "unachieved on this test set". If there are no usable meaning-preserving or meaning-changing variants, the corresponding line reads `n/a` instead of a number.

### Bundled example report

[`examples/superkalam_12/reliability_report.md`](examples/superkalam_12/reliability_report.md) is a real report generated with the `fixture` evaluator on the 12 bundled demo answers, using a fresh temporary calibration (12 answers × 5 runs). It was generated by an earlier version of the report writer, so it lacks the "How to read these numbers" and "Experiment provenance" sections listed below. It shows:

- **Invariance rate:** 70.8% (17/24 meaning-preserving variants within ε on every criterion).
- **Regression detection:** the 0.90 recall target was **not achieved**. Maximum achievable recall was 41.7% (10 of 24 meaning-changing variants flagged), with 32.3% precision at that operating point: TP = 10, FP = 21, FN = 14. The 14 missed variants produced no score drop in the expected direction, so no threshold could catch them.
- **Skipped variants:** none (24 + 24 = 48 variants scored). The demo answers do not trigger no-op detection.

> **This is one stochastic run of the fixture evaluator.** It is not a reproducible benchmark, and it says nothing about any production evaluator. It predates seeded runs; running the demo today with `--seed` gives repeatable numbers, but they will not match this file. A short note at the top of the file, added by hand after generation, says the same; the rest of the file is unedited tool output. Use it to see the format and how to read it, not as a reference score.

The generated `reliability_report.md` contains, in order:

1. **Headline numbers**: invariance rate, and regression precision at recall 0.90 with TP / FP / FN (or the "unachieved" explanation, or `n/a`).
2. **How to read these numbers**: what each headline number does and does not show.
3. **Experiment provenance**: evaluator and identity, dataset, seed, calibration source and K, N.
4. **Variants and operating point**: preserving, mutating and skipped variant counts; the chosen threshold with TP, FP, FN, precision and recall.
5. **Noise floor (calibration)**: σ and ε per criterion.
6. **Per-perturbation breakdown**: invariance rate per preserving perturbation and flag rate per mutating one.
7. **Per-criterion drift heatmap**: mean absolute score change per perturbation and criterion.
8. **Skipped variants**: a table of perturbation, reason and count, or a note that none were skipped.
9. **Top failure modes**: up to five ranked failures, each with a reference-versus-perturbed score table.

The HTML report shows the same record with charts: rate bars, the noise floor, the drift heatmap, an outcome breakdown, and reference-versus-variant scatter plots per criterion.

## Agent skill: LLM Evaluator Reliability Engineer

`skills/llm-evaluator-reliability-engineer/` is an agent skill (a `SKILL.md` workflow with references, an example and two helper scripts) that lets an AI coding agent run this harness as a guided, approval-gated workflow: inspect the project, check readiness, confirm a configuration with you, run **one** experiment into a fresh directory, validate the artifacts, and explain the results without overstating them. It uses the CLI described above and adds no evaluator, metric or scoring of its own.

| Part | Purpose |
|---|---|
| `SKILL.md` | the workflow: inspect, diagnose, configure, execute, interpret, recommend, with the actions that need your approval |
| `references/` | `configuration-guide.md`, `metrics-guide.md`, `report-interpretation.md`, `troubleshooting.md` |
| `examples/example-workflow.md` | one annotated end-to-end fixture run |
| `scripts/preflight.py` | read-only readiness checks (installation, CLI options, answers, report and calibration paths, symlinks, call estimate); standard library only |
| `scripts/summarize_results.py` | loads `results.json` through the project's own validation and checksum, then prints only stored values; exit codes 0 to 6 (0 completed and verified, 1 failed run, 2 usage error, 3 unusable file, 4 invalid content, 5 checksum mismatch, 6 package not importable) |

**Prerequisites.** `evalharness` installed in the Python environment the agent will use (see *Installation*; the skill never installs it for you), and a shell. Python 3.10 or newer is the declared minimum; the project has been tested on Python 3.14.7 only. The live evaluator additionally needs network access and `ANTHROPIC_API_KEY`; the bundled `fixture` evaluator needs neither.

**Installation.** Copy or symlink the `skills/llm-evaluator-reliability-engineer/` directory into a skills location your agent reads. Using the same folder name as the `name` in `SKILL.md` (`llm-evaluator-reliability-engineer`) is recommended. For Claude Code that is `~/.claude/skills/llm-evaluator-reliability-engineer/` (all projects) or `.claude/skills/llm-evaluator-reliability-engineer/` (one project). Where a platform delivers the scripts as text instead of as a folder, they are self-contained: write one unchanged to a temporary file and run it with `python -I`.

**Supported evaluators.** `fixture` (offline; it verifies that the harness works, never your own evaluator) and `superkalam` (the live Claude stand-in, which makes paid API calls and sends answer text to a remote service). Auditing any other evaluator means adding a hand-written branch to `get_evaluator()`; the skill documents that as an advanced change and will only propose it, with the exact diff, for your approval.

**What it will not do without you.** Run a paid or remote evaluator (it shows the call estimate and the exact answers directory first), install anything, use `--recalibrate`, or overwrite or delete files. It always writes into a new directory, runs each experiment once, and treats a run as successful only if the CLI exits 0, all three artifacts exist and the summarizer verifies `results.json`. It reports consistency and sensitivity on your answer set, never whether an evaluator is correct, and it relays which parts of the summary are covered by the checksum.

**Limitations.** The live-evaluator path has not been exercised end to end in development (no paid calls were made); everything about it rests on the code and the offline `fixture` run. The skill supports only the fixed four-criterion rubric and the four built-in perturbations. The skill's tests (`tests/test_skill_preflight.py`, `tests/test_skill_summarize_results.py`) run offline. The upload package for a marketplace is a ZIP of exactly the eight files in that folder; the ZIP is a build artifact and is not committed.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

The suite covers calibration validation and methodology, calibration compatibility and experiment metadata, the shared evaluator-output check, metric edge cases (float-noise ties, the ε boundary, empty and degenerate inputs, unachievable recall, duplicate records), perturbation tag validation, no-op detection, live-evaluator response parsing, the loader, the structure, validation, privacy and atomic writing of `results.json`, the Markdown and HTML reports (including golden reference reports under `tests/golden/`), reproducibility under a fixed seed, CLI input handling and error messages, and the agent skill's two helper scripts. It also passes with `python -m pytest -W error` and with `-W error::UserWarning`. Tests use synthetic scores, the fixture evaluator and stubbed evaluators, so no API key or network is needed. The live Claude call itself is not exercised. Credential-shaped strings in the tests are deliberately fake inputs that check that such values are rejected and never echoed.

## Limitations and future development

### Current limitations

- **Live runs are not reproducible, and demo runs are only reproducible with a seed.** A `fixture` run with `--seed` repeats exactly. Without `--seed` a random seed is chosen (and printed), so consecutive runs differ. The live evaluator cannot be seeded at all. Treat demo output as a demonstration, not a benchmark.
- **Small samples.** Demo mode has 12 answers, so 24 preserving and 24 meaning-changing variants. No confidence intervals are computed, so small differences are not statistically meaningful.
- **Calibration CLI scope.** `calibrate` only uses the bundled demo answers (`--n-answers` selects how many); it has no `--answers` option. `run` computes or reuses a calibration for the answers it is given, and refuses a saved one that does not match; use `--recalibrate` to replace it.
- **Late failure on an unwritable calibration path.** The CLI does not create the parent directory of `--calibration-path`. If that directory is missing or not writable, `run` reports a clean error, but only after the noise-floor experiment has already run. Create the directory first.
- **Fixed perturbation set.** `run` always applies all four perturbations; there is no CLI option to select them. They are English-oriented heuristics: synonym substitution, a marker-word list for clauses, and numeric edits for false facts.
- **One variant per answer per perturbation.** Variants are identified by (reference answer id, perturbation name), and repeats are rejected. Multiple seeds of the same perturbation on one answer are not supported.
- **No-op detection is text-based.** A variant counts as a no-op only if its text is identical to the original or the perturbation tagged it with `identity_fallback`. A trivial change (for example, extra whitespace) counts as a real change.
- **Single target recall.** The 0.9 target is hard-coded, and all shipped meaning-changing perturbations expect a score *decrease*.
- **Live evaluator.** `SuperKalamEvaluator` uses a Claude model set in code as a stand-in for a SuperKalam endpoint. It requires `ANTHROPIC_API_KEY` and makes real API calls. There is **no retry, back-off or rate-limit handling**: one API error, or one invalid response (for example an out-of-range score), ends the run with an error. A partial `results.json` (status `failed`) is written, but there are no reports and no way to resume.
- **Output.** `results.json`, the Markdown report and the HTML report. There is no CSV or other export, `results.json` is a summary that deliberately stores no answer text, and its checksum guards against accidental change, not tampering.

### Not implemented (ideas, not commitments)

These are directions suggested by the limitations above. None exists in the code today.

- Retry with back-off for the live evaluator, and resuming a failed run from its partial results.
- Choosing perturbations from the CLI, and additional perturbation types.
- A `calibrate` command that accepts `--answers` (today `run` calibrates on whatever answers it is given).
- Support for several variants of one perturbation per answer.
- Confidence intervals on the headline metrics.
- An adapter for a production evaluator endpoint.

## License

Apache-2.0. See [LICENSE](LICENSE).
