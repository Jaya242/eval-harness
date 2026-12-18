# Configuration guide

How to choose the inputs of one reliability run, what each costs, and (documentation only) what a custom evaluator would have to look like. Everything here was checked against the EvalGuard (evalharness) source and CLI help; where the CLI is the authority, run `<python> -m evalharness run --help`.

`<python>` below means the interpreter of the environment where `evalharness` is installed. Prefer `<python> -m evalharness ...`; the `evalharness` executable is often not on `PATH` (preflight warns when it is not).

## Commands and options

`run` (the experiment):

| Option | Meaning |
|---|---|
| `--evaluator NAME` | `fixture` (default) or `module:ClassName` for the user's own evaluator (see the last section). |
| `--demo` | Use the 12 bundled demo answers **and force the fixture evaluator**, overriding `--evaluator`. |
| `--dataset DIR` | Directory containing `items.jsonl` (rules below). |
| `--answers DIR` | Legacy: directory of `.txt` reference answers. `--demo`, `--dataset` and `--answers` are mutually exclusive. |
| `--perturbations LIST` | Comma-separated subset of `paraphrase,typo_injection,dropped_clause,injected_false_fact`. Default: all four. |
| `--estimate` | Print the run plan (exact call count, the evaluator's cost estimate) and exit 0 without making any evaluator call. |
| `--yes` | Approve the displayed plan without the interactive question. Only for a *known* cost. |
| `--accept-unknown-cost` | Let a billable evaluator that gave no cost estimate run. Without it that run is refused with zero calls. The user's decision; recorded in the results. |
| `--report DIR` | Where `results.json`, `reliability_report.md`, `reliability_report.html` are written. Default `./out`. Created by the CLI if missing. |
| `--calibration-path FILE` | Calibration file to reuse (if it provably matches) or create. Default `./calibration.json`. **Its parent directory must already exist.** |
| `--k-runs K` | Integer >= 2. Computing a calibration: default 5. Reusing one: omit it to inherit the calibration's K; a different value is a mismatch. |
| `--seed S` | Integer >= 0. Random if omitted (the CLI prints the seed it chose). If given, it is also compared with the calibration's recorded seed. |
| `--recalibrate` | Replace an existing calibration file. Needs the user's approval. |

`calibrate` (noise floor only): `--evaluator`, `--demo`, `--dataset DIR`, `--yes`, `--accept-unknown-cost`, `--out FILE` (default `./calibration.json`), `--k-runs`, `--n-answers N` (>= 1), `--seed`, `--recalibrate`. It has **no `--answers`**, and without `--dataset` it uses the bundled demo answers, so a calibration made that way is not valid for the user's own data. Prefer `run`, which calibrates on the dataset it is given.

Hazards in the defaults (the skill always passes explicit paths so none of these can touch the user's files):

- `--report` defaults to `./out` and `--calibration-path` to `./calibration.json`, in the current directory. Either may already hold the user's earlier work.
- **If you omit `--dataset`, `--answers` and `--demo`, the CLI silently uses the bundled demo answers, whatever `--evaluator` says.** With a remote evaluator that would send demo text to a remote service and record `dataset_source: demo`. Always pass `--dataset DIR` explicitly for a run of the user's evaluator, and have the user confirm the directory (see SKILL.md).
- `--demo` together with any `--evaluator` runs the fixture evaluator.

## Dataset (`--dataset DIR`)

- `DIR/items.jsonl`, UTF-8, one JSON object per line: `id` (a safe label, 1-64 chars of letters, digits, `. _ -`; never shown to the evaluator) and `answer` required; `question` and `reference_answer` optional, and each is all-or-none across the dataset. Text is preserved exactly (no trimming); whitespace-only text, duplicate ids or JSON keys, unknown fields, wrong types and invalid Unicode are errors that name the line and field but never echo the answer. At most 32 MiB.
- The question and reference answer, when present, go to the evaluator with the original and with every variant unchanged.

## Legacy reference answers (`--answers DIR`)

- Only `*.txt` files directly inside `DIR` (not recursive), read as UTF-8 (a BOM is tolerated), sorted by name.
- Each file is one answer; the **filename stem is the answer id**, which appears in `results.json` and both reports. Choose stems that are safe to show.
- A missing directory, no `.txt` files, invalid UTF-8, or an empty or whitespace-only file is an error.
- There are no gold labels or expected scores. Nothing here can say whether a score is correct.

## K, N and the seed

- **K** (runs per answer): each reference answer is scored K times with no change. The sample standard deviation (Python's `statistics.stdev`, which divides by K − 1) of those K scores is computed per criterion for each answer; **σ is the mean of those per-answer deviations**, and **ε = 3σ**. A small K gives a shaky σ (K = 2 is the minimum); larger K costs proportionally more calls.
- **N** (number of reference answers): the sample size for every rate. With N = 12 each preserving-variant rate moves in steps of 1/24, each per-perturbation rate in steps of 1/12. No confidence intervals are computed.
- **Seed**: one base seed is expanded (SHA-256, per purpose) into separate seeds for the evaluator and for each perturbation, so the same seed, K, answers, evaluator and package version reproduce a fixture run. An evaluator that is not seedable (for example one that calls a remote model with no sampling seed) cannot be made repeatable by a seed. If the user does not pass `--seed`, the CLI prints and records the generated one.

## Calibration reuse and compatibility

`run` computes a calibration when the file does not exist, and reuses an existing file only if it matches. Compared fields: evaluator name, evaluator identity (whatever the evaluator exposes as `identity`; the fixture's is its scorer version, noise level and rubric hash), K, N, a fingerprint of the answers, the criteria, and the seed (only when `--seed` is passed). Package and Python versions are not compared. Matching is checked from metadata, with no evaluator call, before anything is scored.

- Mismatch: the run stops with an error naming the differing fields and says the file was not modified. Do **not** work around it with `--recalibrate`; ask the user (it overwrites the file).
- A calibration file made for different answers, a different K or another evaluator is therefore refused rather than silently reused.
- A reused calibration is recorded in the results as `loaded`; a new one as `computed`.

## Call count, cost estimate and approval

`run --estimate` prints all of this and makes no calls; show its output, do not recompute it.

| Part | Calls |
|---|---|
| New calibration | N × K (0 when a compatible calibration file is reused) |
| Scoring the references | N |
| Scoring the variants | every variant that will really be scored, at most 4 × N (variants the perturbation could not change are skipped and not counted) |

Example: N = 12, K = 5, new calibration: 60 + 12 + 48 = 120 calls; the real fixture run recorded `calibration=60, reference_scoring=12, variant_scoring=48`. A call that raises still counts, because it reached the evaluator.

Cost comes only from the evaluator's own `estimate_cost`, with a stated basis, and is an estimate made before the run, not a bill. Rules:

1. An evaluator that declares `makes_external_calls = False` is recorded as zero external cost and needs no approval.
2. Any other evaluator is billable: the CLI asks "Make up to N evaluator calls?" (default no; no input means no) or accepts `--yes`.
3. A billable evaluator **with no estimate has an unknown cost**. The CLI refuses it (exit 1, zero calls) unless `--accept-unknown-cost` is also passed. A typed "y" or `--yes` alone does not accept an unknown cost.
4. The harness never retries. An SDK's own retries are extra billable calls that the count does not include; a correct evaluator disables them or states them in its estimate. Timeouts are the evaluator's responsibility.
5. The plan, the estimate and the approval are recorded in `results.json` (`execution.cost`) and shown in both reports.

## Output layout

One new directory per run is the safe pattern:

```
runs/<name>/
  calibration.json            (the file you passed to --calibration-path)
  results.json                (the record of the run, with a checksum)
  reliability_report.md
  reliability_report.html
```

A completed run **replaces** `results.json` and both reports in the report directory. A failed run writes a partial `results.json` (status `failed`) and no reports, and never replaces a *completed* `results.json` already there. Use a fresh directory so neither can happen.

## Custom evaluators (`--evaluator module:ClassName`)

Run from the directory containing `my_module.py` (the current directory is searched), or install the package. No harness source is edited.

```python
from evalharness.types import CostEstimate, EvalInput, EvalResult

class MyEvaluator:
    name = "my-evaluator"
    identity = {"model": "model-id", "prompt_version": "1"}   # optional
    seedable = False                                          # optional
    makes_external_calls = True                               # optional; False only if it never leaves the process
    def estimate_cost(self, n_calls: int) -> CostEstimate | None: ...   # optional
    def evaluate(self, item: EvalInput) -> EvalResult:
        return item.result({"understanding": 7, "structure": 6, "facts": 8, "depth": 5})
```

- `__init__` takes no arguments (or only `seed=` when `seedable = True`); read credentials from environment variables inside it.
- `name`: letters, digits and `. _ + -` with single spaces, up to 64 characters, starting with a letter or digit; no URLs, paths or credential-like text. `identity`: lower_snake_case keys (not credential-like) to short labels; it is what calibration compatibility compares, so include whatever changes behaviour (model id, prompt version or hash, settings).
- `evaluate` returns exactly `understanding`, `structure`, `facts`, `depth`, each finite and within 0-10. Invalid output stops the run and is never clipped or replaced by a score.
- `item.answer`, `item.question` (or `None`), `item.reference_answer` (or `None`), and an opaque `item.id` are all it receives. No perturbation name or description, original-or-variant flag, expected outcome, dataset id, calibration data or harness metadata ever reaches it.
- It runs in the harness's own process, unsandboxed, with the user's environment and network. It must not log prompts, answers or credentials, and should not retry silently.
- Errors from importing or constructing it are reported by exception type only, because the text can hold credentials.

The repository ships `examples/byo_evaluator/` (a free local demonstration evaluator, not an LLM, and an Anthropic-SDK judge) and `docs/custom-evaluator.md`. The skill's own tests cover its scripts only; they do not test any evaluator.
