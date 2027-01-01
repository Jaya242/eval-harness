# EvalGuard

**Which AI model can you trust?** EvalGuard helps you find out with evidence, not a hunch. It does two things:

1. **Compares models** (Claude, GPT, Gemini) on how well they check claims against a paper, and on how steady their answers are.
2. **Tests an AI grader** (an "LLM-as-a-judge") to see whether its scores can be relied on.

### [Try the live demo: evalguard-verify.onrender.com](https://evalguard-verify.onrender.com)

No install needed. The demo tab shows real results without a key. To run your own paper you bring your own API key, which the server never stores. The free host sleeps when idle, so the first load can take up to a minute.

![The EvalGuard web page: summary cards and the model-picking advice](docs/images/verify-overview.png)

**Contents:** [Why it exists](#why-it-exists) · [Two tools in one](#two-tools-in-one) · [Compare models on claims](#compare-models-on-claims) · [Test an AI grader](#test-an-ai-grader-for-reliability) · [Security and privacy](#security-and-privacy) · [Limitations](#limitations-and-future-development) · [More docs](docs/)

## Why it exists

AI models now check our claims, summarise our papers and grade our work. But models disagree with each other, and the same model can answer the same question differently twice. Choosing one on reputation alone is a guess. EvalGuard measures how right and how steady a model actually is on *your* material, and tells you plainly when the evidence is too thin to pick a winner.

## Two tools in one

| | **Compare models on claims** | **Test an AI grader** |
|---|---|---|
| **Question** | Which model is right most often when checking claims against my paper, and which gives the same answer every time? | How much do my grader's scores wobble, do harmless edits move them, and does it notice real damage? |
| **You give it** | A paper (PDF, text or Markdown) and the models to compare | A folder of answers and a grader (a small Python class) |
| **You get** | A leaderboard, charts and plain-language advice | A noise floor, an invariance rate and a regression report |
| **Needs an API key?** | For your own run, yes. The demo, no. | Only if your grader calls an LLM |
| **Start here** | [The live site](https://evalguard-verify.onrender.com) or [`evalharness serve`](#run-it-yourself) | [Quick start](#quick-start-no-key-needed) |

**New in 0.2.0:** the model comparison (`verify`), the web page (`serve`) with charts and a model-picking guide, harder reworded claims (`--reword-with`), and a one-click Render deploy ([docs/hosting.md](docs/hosting.md)).

**Who it is for:** AI/ML and applied-AI engineers, LLM application and agent developers, AI startups and agencies, and researchers who use an LLM to score other models' answers and want to know whether those scores can be trusted. The model comparison (`verify`) also suits anyone choosing between models for a document-checking task.

**What it does not do:** it is not a chatbot, a monitoring dashboard, a factuality checker or a replacement for LangSmith, DeepEval, Braintrust or MLflow. It does not tell you whether your grader is correct (human-verified reference scores are not supported yet), and it cannot sandbox the grader code you give it.

**Agent skill:** a guided, approval-gated workflow that lets an AI coding agent run EvalGuard for you is listed on Agensi: [https://www.agensi.io/skills/llm-evaluator-reliability-engineer](https://www.agensi.io/skills/llm-evaluator-reliability-engineer).

## Compare models on claims

### How it works

1. **You give it a paper** (PDF, .txt or .md).
2. **It builds a test from the paper itself.** Real sentences become the **true claims**. Each gets a **false twin** made by changing one number, adding a "not", or swapping a word. The paper is its own answer key, so nobody has to label anything.
3. **Every model you pick judges every claim:** "supported", "contradicted" or "not stated", and must quote the passage that proves it. Code checks the quote really appears in the paper.
4. **Each claim is asked several times**, so the tool can measure how steady a model is.
5. **You get a leaderboard, charts and advice.** Add a "claim rewriter" model for harder, reworded claims, so a model cannot pass by matching the paper's exact sentence.

![Leaderboard and charts](docs/images/verify-charts.png)

### What the numbers mean

| Number | Plain meaning |
|---|---|
| **Accuracy** | How often the model's most common answer across runs was right |
| **95% range** | Where its true accuracy probably sits. It is wide when there are few claims, and overlapping ranges mean the models cannot be told apart |
| **Flip rate** | How often it changed its answer between runs (noise). Lower is steadier |
| **False support** | How often it called a *false* claim supported. This is the worst mistake |
| **Quote found** | How many of its quoted passages really exist in the paper |

### Choosing a model from the results

- **Ranges overlap or models tie?** The page says so. Use a longer paper (more claims), more runs, or the claim rewriter, then pick on price, speed and rate limits.
- **A wrong "supported" is costly** (legal, medical, finance)? Weigh *false support* most.
- **Need the same answer every time?** Weigh *flip rate* most.
- This ranks models on **one paper and one claim set**. It is not a general ranking. Test on documents like yours.

### Run it yourself

**On your computer** (Python 3.10 or newer):

```bash
pip install "evalharness[web] @ git+https://github.com/Jaya242/eval-harness@main"
export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY / OPENAI_API_KEY, typed in your own terminal
evalharness serve                # then open http://127.0.0.1:8765
```

Leave a key box blank on the page and it uses the key from your terminal. An optional, off-by-default "Remember my keys on this device" box keeps keys in your own browser.

![The "run your own" form](docs/images/verify-run.png)

**From the terminal:**

```bash
evalharness verify --paper paper.pdf \
  --model gemini:gemini-3.1-flash-lite --model gemini:gemini-3.5-flash-lite \
  --n-claims 10 --k-runs 3 --seed 1 --price-per-call 0
```

Add `--estimate` to see the plan and call count without calling any model, and `--reword-with provider:model` for harder claims. It shows the plan and waits for your approval before spending anything. Full options: [docs/verify.md](docs/verify.md).

**Host your own copy:** `evalharness serve --hosted` makes every visitor bring their own key, and the repo includes a free one-click Render deploy. See [docs/hosting.md](docs/hosting.md).

### Keys and privacy

- The paper text and the claims are sent to the model providers you choose. Do not use a confidential paper with a provider you do not trust.
- On the public demo site (or any hosted copy) the paper and your key pass through that server on the way to the provider. The server keeps the key in memory for the run only and never saves or logs it.
- Details: [Security and privacy](#security-and-privacy).

## Test an AI grader for reliability

If you use an LLM to score answers, you need to know whether its scores mean anything. EvalGuard scores the same answers repeatedly (the **noise floor**), then scores slightly edited versions: harmless edits such as typos should not move the score, while real damage such as a dropped clause or a false fact should.

> **Reliability is not correctness.** EvalGuard measures stability and sensitivity. A grader can be perfectly consistent and consistently wrong. No number here shows its grades are right.

### Quick start (no key needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .                                   # from a clone of this repository
cd examples/byo_evaluator
evalharness run --dataset dataset \
  --evaluator local_demo_evaluator:LocalDemoEvaluator --seed 7 --k-runs 3
```

That uses a **local demonstration evaluator** (text heuristics plus noise; free; not an LLM) so you can see the workflow with no key. Then see [docs/quickstart.md](docs/quickstart.md), [connect your own evaluator](docs/custom-evaluator.md), the [dataset format](docs/dataset-format.md), the [metrics](docs/metrics.md), the [results.json schema](docs/results-schema.md) and the [demo guide](docs/demo.md) (including the exact steps for a real LLM judge, which needs your own credentials and approval of the cost).

### Bring your own evaluator

```python
# my_evaluator.py
from evalharness.types import EvalInput, EvalResult

class MyEvaluator:
    name = "my-grader"
    identity = {"model": "my-model-id", "prompt_version": "1"}   # optional; what a calibration depends on

    def evaluate(self, item: EvalInput) -> EvalResult:
        # item.answer, item.question (or None), item.reference_answer (or None)
        scores = call_your_llm(item)          # your code, your provider
        return item.result(scores)            # four criteria, 0-10 each
```

```bash
evalharness run --dataset ./dataset --evaluator my_evaluator:MyEvaluator
```

- **Isolation.** Your evaluator receives only the answer, the question and the reference answer, through one frozen `EvalInput` object, identically for originals and perturbed variants. It never receives the perturbation name or description, an original-or-variant flag, expected outcomes, the dataset id, calibration data or harness metadata. Each call gets a new opaque id.
- **Trust.** `--evaluator module:Class` imports and runs your code **inside EvalGuard's process**, with your permissions, environment and network. It is not sandboxed. Load only code you trust.
- **Dataset.** `--dataset DIR` reads `DIR/items.jsonl` (`id` and `answer` required; `question` and `reference_answer` optional). See [docs/dataset-format.md](docs/dataset-format.md). Legacy `--answers DIR` of `.txt` files still works.
- **Cost approval.** An evaluator that may call an external service is never run before EvalGuard prints the exact number of calls and the evaluator's own cost estimate and you confirm (or pass `--yes`). `--estimate` prints the plan and stops. A billable evaluator with no estimate has an *unknown cost*: it is shown as unknown, never free, and the run is **refused** unless you also pass `--accept-unknown-cost` (a "y" or `--yes` alone is not enough; the override is recorded in the results). There are no automatic retries.
- **Credentials.** Use environment variables (`export ANTHROPIC_API_KEY=...` in your own shell). EvalGuard never reads, prints, logs or stores them.

Full guide: [docs/custom-evaluator.md](docs/custom-evaluator.md).

## Overview

Teams increasingly use LLMs to score free-text answers: essays, exam responses, support replies. A judge is only useful if its scores mean something, and that is rarely checked. EvalGuard measures three failure modes:

| Problem | Question it answers |
|---|---|
| **Evaluator noise** | If I score the *identical* answer several times, how much does the score move on its own? |
| **Inconsistency under harmless changes** | If I paraphrase an answer or add realistic typos without changing its meaning, does the score stay within the noise floor? |
| **Missed degradation** | If I drop an analytical clause or corrupt a fact, does the score move in the expected direction, by enough to be flagged? |

Without the noise floor you cannot tell "the evaluator noticed something" from "the evaluator is just stochastic". Without separating *meaning-preserving* from *meaning-changing* perturbations, one aggregate number can hide a real regression behind an unrelated improvement. EvalGuard keeps those groups separate.

The bundled rubric has four criteria, each scored 0–10: `understanding`, `structure`, `facts`, `depth`. The bundled demo answers are UPSC-style essay answers.

## Key capabilities

- **Noise-floor calibration**: repeated, unperturbed evaluations produce a per-criterion σ and tolerance ε = 3σ.
- **Repeated evaluator scoring**: every reference answer is scored K times (default 5) during calibration.
- **Calibration compatibility**: a saved calibration is reused only if it provably matches the run (evaluator, K, answers, criteria and, when `--seed` is given, the seed). A mismatch stops the run and names the differing fields; `--recalibrate` replaces a calibration explicitly.
- **Reproducible runs**: one `--seed` drives the fixture evaluator and every perturbation, so a seeded fixture run repeats exactly. An evaluator that cannot be seeded stays unrepeatable.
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

## How the reliability test works

`evalharness run` executes this pipeline:

```
Load answers → Calibrate evaluator → Score original answers
   → Generate perturbed variants → Score variants
   → Calculate metrics → Write results.json → Write reports
```

1. **Load answers** — a JSONL dataset (`--dataset`), a directory of `.txt` files (`--answers`; one answer per file, filename stem = answer id) or the 12 bundled demo answers. Text must be non-empty UTF-8.
   **Plan and approve** — after the calibration check and before any evaluator call, the exact call count and the evaluator's cost estimate are shown and (for a possibly billable evaluator) approved.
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

`--seed` takes an integer of 0 or more. One base seed is expanded, with SHA-256 and one label per purpose, into independent seeds for the evaluator (calibration and run) and for each perturbation of each answer. If you do not pass `--seed`, the CLI picks one, prints it (`pass --seed N to reproduce this run`) and records it. With the same seed, K, answers, evaluator and package version, a `fixture` run reproduces the same results: the same `content_sha256` in `results.json`. An evaluator that cannot be seeded (for example one that calls a remote model with no sampling seed) is not made repeatable by a seed.

### Calibration reuse and compatibility

`--calibration-path` names the calibration file to reuse or create (its parent directory must already exist). A file that exists is reused only if it matches this run on: evaluator name and identity (whatever the evaluator exposes as its `identity`; the fixture's is its scorer version, noise level and rubric hash), K, N, a fingerprint of the answers, the criteria, and, only if you pass `--seed`, the seed. Package and Python versions are not compared. The check uses stored metadata and makes no evaluator call. If anything differs, the run stops with an error naming the fields, and the file is not modified. Omit `--k-runs` to inherit the calibration's K. `--recalibrate` replaces the file with a fresh calibration. A file that is not a valid calibration is never overwritten without `--recalibrate`.

### Results and reports

`results.json` is the single record of a run. It holds the status (`completed` or `failed`), the experiment (evaluator and identity, K, N, answer fingerprint), the seed, the rubric, the calibration reference and noise floor, the per-answer and per-variant scores and deltas, the metrics, warnings, safe error records, execution metadata, and a `content_sha256` checksum. It stores no answer or variant text, no paths and no exception messages; reference ids (answer file stems) do appear. The checksum covers the experiment and its results, and deliberately excludes the `execution` block and the `harness_version` and `python_version` fields. It guards against accidental change, not tampering. The file is validated on load and written atomically, and an existing `results.json` is replaced only if it is itself a results file written by this version.

The two reports are renderings of that record and compute no metric of their own. Only a completed run has reports; the Markdown and HTML files in a report directory can therefore be left over from an earlier run when the latest run failed.

## Architecture

```
evalharness/
├── cli.py            Typer CLI: `calibrate` and `run` commands, cost approval
├── cost.py           call-count plan and evaluator cost estimates
├── variants.py       builds a perturbed variant while keeping its question/reference
├── evaluators/custom.py  loads `module:Class` and enforces the EvalInput boundary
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
│   ├── fixture.py    `FixtureEvaluator`: offline, no credentials, noisy by design
├── claimcheck/       the `verify` and `serve` commands: claims.py (labelled claims from a paper),
│                     reword.py (checked rewrites), providers.py (Anthropic/OpenAI/Gemini),
│                     verify.py, metrics.py, runner.py (results assembly), reuse.py, report.py,
│                     source.py (PDF reading), cli.py, web.py (standard-library server and job
│                     runner), web_page.html (the page, with inline-SVG charts), demos/ (real
│                     precomputed results shown on the demo tab)
├── perturbations/    one module per perturbation + `registry.py`
├── rubrics/          the 4-criterion rubric text (`FOUR_CRITERIA_RUBRIC`)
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

**Perturbations** (all rule-based and reproducible given a seed; none is LLM-backed)

| Name | Effect | What it does |
|---|---|---|
| `paraphrase` | preserve | Deterministic synonym substitution |
| `typo_injection` | preserve | Replaces ~2% of letters with a QWERTY-adjacent key |
| `dropped_clause` | mutate → `depth` ↓ | Removes the first sentence containing a discourse marker (falls back to the last sentence) |
| `injected_false_fact` | mutate → `facts` ↓ | Alters one number: a year if there is one, otherwise a percentage, otherwise an integer |

Evaluators plug in through `--evaluator module:ClassName` (no source change needed; see above). Perturbations are registered in `perturbations/registry.py`.

## Installation

Python 3.10 or newer is declared (`requires-python`). Tested: Python 3.11, 3.12 and 3.14 (full test suite, plus an install of the built wheel into a clean virtual environment on each). Python 3.10 and 3.13 are declared-compatible but have **not** been tested. Not published to PyPI. Install from GitHub (needs git), pinned to a release tag, or from a clone:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/Jaya242/eval-harness@v0.2.0"
# or, from a clone of this repository:
pip install .            # users: runtime dependencies pydantic, rich, typer
pip install -e ".[dev]"  # contributors: adds pytest
```

`python -m evalharness ...` works as well as the `evalharness` command.

## Running an experiment

```bash
evalharness run --demo --seed 7 --report ./out                      # built-in fixture, no key
evalharness run --dataset ./dataset --evaluator my_evaluator:MyEvaluator \
    --seed 1 --k-runs 5 --report ./out --calibration-path ./cal.json
evalharness run --dataset ./dataset --evaluator my_evaluator:MyEvaluator --estimate   # plan only, no calls
```

Outputs, in `--report` (default `./out`): `results.json` (machine-readable, [schema](docs/results-schema.md)), `reliability_report.md` and `reliability_report.html`. Open the HTML in a browser or the Markdown in any viewer. Each report lists the evaluator identity, dataset fingerprint, seed, configuration, call counts, the cost estimate and how it was approved, noise floor, invariance and regression results per perturbation, individual outcomes, skipped variants, failures and the statistical caveats. A failed run writes a partial `results.json` with `status: "failed"` and no reports; it never replaces an earlier completed one.

## Configuration

### `evalharness calibrate`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | `fixture` or `module:ClassName` |
| `--demo` | off | Use the fixture evaluator (overrides `--evaluator`) |
| `--dataset` | bundled demo | Directory containing `items.jsonl` |
| `--yes` | off | Approve the displayed call count and cost estimate without asking |
| `--accept-unknown-cost` | off | Allow a billable evaluator with no cost estimate to run (otherwise refused) |
| `--out` | `./calibration.json` | Where to save the calibration |
| `--k-runs` | `5` | Runs per reference answer (minimum 2) |
| `--n-answers` | all | Number of answers to use (minimum 1) |
| `--seed` | random | Seed (0 or more); a random one is printed if omitted |
| `--recalibrate` | off | Replace `--out` if it already exists |

### `evalharness run`

| Option | Default | Meaning |
|---|---|---|
| `--evaluator` | `fixture` | `fixture` or `module:ClassName` (see above) |
| `--demo` | off | Use the fixture evaluator and the bundled demo answers |
| `--dataset` | none | Directory containing `items.jsonl` |
| `--answers` | none | Legacy: directory of `.txt` answers. `--demo`, `--dataset` and `--answers` are mutually exclusive; with none, the demo answers are used |
| `--perturbations` | all four | Comma-separated subset of `paraphrase,typo_injection,dropped_clause,injected_false_fact` |
| `--estimate` | off | Show the call count and cost estimate, then stop; makes no evaluator calls |
| `--yes` | off | Approve the displayed, *known* estimate without prompting (recorded in results) |
| `--accept-unknown-cost` | off | Allow a billable evaluator that gave no cost estimate to run. Without it such a run is refused with zero calls |
| `--report` | `./out` | Output directory (created if missing) |
| `--calibration-path` | `./calibration.json` | Calibration file to reuse if it provably matches, or to create (its parent directory must exist) |
| `--k-runs` | `5` | Runs per answer when computing a calibration (minimum 2); omit to inherit a reused calibration's K |
| `--seed` | random | Seed (0 or more); if given, also checked against a reused calibration's seed |
| `--recalibrate` | off | Replace an existing calibration instead of reusing it or stopping on a mismatch |

The target recall (0.9) and ε = 3σ are fixed definitions, not options.

**Errors and exit codes.** Usage errors (a value below a minimum, a negative seed) exit 2 before anything runs. Expected failures (a bad dataset or calibration file, an unknown evaluator or perturbation, a module that cannot be imported, an invalid evaluator interface, malformed evaluator output, an evaluator exception, a declined approval) print a one-line message and exit 1 without a traceback. Messages about evaluator or import failures show the exception *type* only, because the text can contain model output or credentials.

## Troubleshooting

| Message | Meaning / fix |
|---|---|
| `Module 'x' was not found` | Run from the directory containing `x.py`, or install the package. |
| `has no evaluate(self, item) method` / `no attribute 'Cls'` | Check the class name and that `evaluate` exists. |
| `Constructing ... raised TypeError` | The constructor must take no arguments (or only `seed=` if `seedable = True`). |
| `evaluator_name must be a short label` | `name`/`identity` must be short plain labels with no URLs, paths or credential-like text. |
| `calibration failed (invalid_evaluator_output ...)` | Your evaluator returned something other than an `EvalResult` with exactly the four criteria, finite, 0-10. Use `item.result({...})`. |
| `Calibration is incompatible with this run` | Evaluator identity, K, dataset or seed changed. Re-run with `--recalibrate`, or a different `--calibration-path`. |
| `Not approved. No evaluator calls were made.` | You declined or there was no input. Use `--yes` to approve non-interactively. |
| `Refused: ... gave no cost estimate` | Your billable evaluator has no `estimate_cost` (or returned `None`), so the cost is unknown and no calls were made. Add `estimate_cost`, or pass `--accept-unknown-cost` knowingly. |
| `All calibration epsilon values are 0` | Every repeat gave identical scores (deterministic or cached), so any change counts as drift. The invariance rate is not meaningful. |
| `items.jsonl line N: ...` | A dataset error; N and the field name are given, the answer text is not. |

## Security and privacy

- Custom evaluators run **in-process and unsandboxed**; you are responsible for the code you load. Importing it can run arbitrary code.
- `evalharness run` and `calibrate` make **no network calls themselves** (no HTTP dependency); network access happens only inside the evaluator you supply. `evalharness verify` is different: it calls the provider you name (Anthropic, OpenAI or Gemini) through that provider's own SDK, and **sends the paper text and claims to it**. The SDKs are optional extras and are imported only when used.
- Credentials are never printed, logged, saved or put in reports by EvalGuard. The CLI never reads a key itself (the provider SDK reads its own environment variable); the optional web page (`evalharness serve`) accepts a key in the request, passes it straight to the SDK, and drops it when the run ends; error output withholds exception text for evaluator and import failures. `results.json` stores no answer text and no paths. (`verify_results.json` stores the claim sentences, which are quotes from your paper, and the paper's file name; it stores no key.) Do not put secrets in `name`, `identity` or `basis` (they are validated, but heuristically).
- On the public demo site (or any `--hosted` deployment), the paper and your key pass through that server on their way to the provider. The server keeps the key only until the model clients exist and discards the paper with the run; it logs nothing. Use a confidential paper only on a copy you host yourself.
- A calibration file and `results.json` are plain files you can inspect. The checksum guards against accidents, not tampering.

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

**Operating point.** EvalGuard sweeps the threshold and reports the one with the *smallest* recall that still meets the 0.9 target, which gives the best precision among qualifying points. If no threshold reaches 0.9, the report marks the target **unachieved** and shows the maximum achievable recall and the precision there. It never reports a recall below target as if it met it. TP, FP, FN, precision, recall and the "missed" list are all computed from the variants actually flagged at the reported threshold.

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

[`examples/fixture_demo_12/reliability_report.md`](examples/fixture_demo_12/reliability_report.md) is a real report generated with the `fixture` evaluator on the 12 bundled demo answers, using a fresh temporary calibration (12 answers × 5 runs). It was generated by an earlier version of the report writer, so it lacks the "How to read these numbers" and "Experiment provenance" sections listed below. It shows:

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

The packaged skill is listed on Agensi: [https://www.agensi.io/skills/llm-evaluator-reliability-engineer](https://www.agensi.io/skills/llm-evaluator-reliability-engineer). The source of that skill is the folder described below.

`skills/llm-evaluator-reliability-engineer/` is an agent skill (a `SKILL.md` workflow with references, an example and two helper scripts) that lets an AI coding agent run this harness as a guided, approval-gated workflow: inspect the project, check readiness, confirm a configuration with you, run **one** experiment into a fresh directory, validate the artifacts, and explain the results without overstating them. It uses the CLI described above and adds no evaluator, metric or scoring of its own.

| Part | Purpose |
|---|---|
| `SKILL.md` | the workflow: inspect, diagnose, configure, execute, interpret, recommend, with the actions that need your approval |
| `references/` | `configuration-guide.md`, `metrics-guide.md`, `report-interpretation.md`, `troubleshooting.md` |
| `examples/example-workflow.md` | one annotated end-to-end fixture run |
| `scripts/preflight.py` | read-only readiness checks (installation, CLI options, answers, report and calibration paths, symlinks, call estimate); standard library only |
| `scripts/summarize_results.py` | loads `results.json` through the project's own validation and checksum, then prints only stored values; exit codes 0 to 6 (0 completed and verified, 1 failed run, 2 usage error, 3 unusable file, 4 invalid content, 5 checksum mismatch, 6 package not importable) |

**Prerequisites.** `evalharness` installed in the Python environment the agent will use (see *Installation*; the skill never installs it for you), and a shell. Python 3.10 or newer is declared; tested on 3.11, 3.12 and 3.14. The bundled `fixture` evaluator needs no network access or credentials; an adapter you add yourself may.

**Installation.** Copy or symlink the `skills/llm-evaluator-reliability-engineer/` directory into a skills location your agent reads. Using the same folder name as the `name` in `SKILL.md` (`llm-evaluator-reliability-engineer`) is recommended. For Claude Code that is `~/.claude/skills/llm-evaluator-reliability-engineer/` (all projects) or `.claude/skills/llm-evaluator-reliability-engineer/` (one project). Where a platform delivers the scripts as text instead of as a folder, they are self-contained: write one unchanged to a temporary file and run it with `python -I`.

**Supported evaluators.** The offline `fixture` (it verifies that the harness works, never your own evaluator) and your own evaluator as `--evaluator module:ClassName`. The skill's helper scripts accept that form but never import or run it, and the skill will not run one without your confirmation that you wrote or reviewed it, the exact call count and cost from `run --estimate`, and your decision on any unknown cost.

**What it will not do without you.** Run a custom evaluator (it shows the exact call count, cost estimate and dataset directory from `--estimate` first, and never adds `--yes` or `--accept-unknown-cost` itself), install anything, use `--recalibrate`, or overwrite or delete files. It always writes into a new directory, runs each experiment once, and treats a run as successful only if the CLI exits 0, all three artifacts exist and the summarizer verifies `results.json`. It reports consistency and sensitivity on your answer set, never whether an evaluator is correct, and it relays which parts of the summary are covered by the checksum.

**Limitations.** Only the offline `fixture` workflow has been exercised end to end by an agent. The skill's scripts and tests cover environment, path, dataset-file and results checks; no test covers a custom evaluator running under an agent. The skill supports only the fixed four-criterion rubric and the four built-in perturbations. The skill's tests (`tests/test_skill_preflight.py`, `tests/test_skill_summarize_results.py`) run offline. The upload package for a marketplace is a ZIP of exactly the eight files in that folder; the ZIP is a build artifact and is not committed.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

The suite covers calibration validation and methodology, calibration compatibility and experiment metadata, the shared evaluator-output check, metric edge cases (float-noise ties, the ε boundary, empty and degenerate inputs, unachievable recall, duplicate records), perturbation tag validation, no-op detection, the loader, the structure, validation, privacy and atomic writing of `results.json`, the Markdown and HTML reports (including golden reference reports under `tests/golden/`), reproducibility under a fixed seed, CLI input handling and error messages, and the agent skill's two helper scripts. The `verify` command and the web server have their own offline tests (fake models, a local test server, key-handling and request-validation checks). It also passes with `python -m pytest -W error` and with `-W error::UserWarning`. Tests use synthetic scores, the fixture evaluator and stubbed evaluators, so no API key or network is needed. Credential-shaped strings in the tests are deliberately fake inputs that check that such values are rejected and never echoed.

## Limitations and future development

### Current limitations

- **Consistency is not correctness.** Nothing here validates the grader's grades against human judgement.
- **Invariance has a built-in false-violation floor.** Each variant is compared with a single original score and both are noisy draws, so even a steady evaluator exceeds a 3σ band on some variants by chance. There is no null-perturbation control yet; treat a low rate as a lead to inspect, not a verdict.
- **Small samples; rough σ.** No confidence intervals. σ is estimated from N×K scores.
- **Perturbations are heuristics** (English-oriented synonym, marker-word and number edits) and are test cases, not guaranteed meaning-preserving or quality-changing edits. Some answers cannot be perturbed; those variants are skipped and listed.
- **Remote models are not deterministic;** `--seed` fixes only EvalGuard's own randomness and a seedable evaluator's.
- **Unsandboxed in-process evaluators; adapter-owned timeouts.** There is no command/subprocess adapter, no worker-thread timeout and no EvalGuard retry or rate-limit handling: one failed call ends the run (a partial `results.json` is kept, no resume).
- **Cost estimates come only from your evaluator,** are made before the run, and are not bills. The call count is exact for the plan, but a retry or extra call inside your evaluator is not counted unless your estimate includes it.
- **Fixed four-criterion rubric and fixed perturbation set** (a subset can be chosen); one variant per answer per perturbation; a single 0.9 target recall; all meaning-changing perturbations expect a score decrease.
- **Not verified:** the shipped Anthropic example has not been run against the live API. Python 3.10 and 3.13 are untested. Windows is untested. The skill's workflow documents `--evaluator module:Class` and cost approval but has not been exercised by an agent against a real custom evaluator.
- **Output.** `results.json`, Markdown and HTML only; no CSV; no run-to-run comparison command.
- **`verify` ranks models on one paper and one claim set,** with labels made by mechanical edits (some sentences lose meaning out of context, so a few labels may be unfair) and plain true claims that are copied sentences. A reworded claim is checked by code but can still shift meaning slightly. It has been run live by the author against Gemini models only; the Anthropic and OpenAI adapters are covered by tests with the network replaced, so expect to report issues there. See [docs/verify.md](docs/verify.md).

### Not implemented (ideas, not commitments)

Run comparison (`compare`), a null-perturbation control for invariance, human-verified reference scores, a command/subprocess adapter, retry with back-off and resume, confidence intervals, more perturbation types, publication to PyPI.

## License

Apache-2.0. See [LICENSE](LICENSE).
