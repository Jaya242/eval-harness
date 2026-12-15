# Configuration guide

How to choose the inputs of one reliability run, what each costs, and (documentation only) what a custom evaluator would have to look like. Everything here was checked against the EvalHarness source and CLI help; where the CLI is the authority, run `<python> -m evalharness run --help`.

`<python>` below means the interpreter of the environment where `evalharness` is installed. Prefer `<python> -m evalharness ...`; the `evalharness` executable is often not on `PATH` (preflight warns when it is not).

## Commands and options

`run` (the experiment):

| Option | Meaning |
|---|---|
| `--evaluator NAME` | `fixture` (default). Any other name is an error unless an adapter was added to the checkout (see the last section). |
| `--demo` | Use the 12 bundled demo answers **and force the fixture evaluator**, overriding `--evaluator`. |
| `--answers DIR` | Directory of reference answers (rules below). |
| `--report DIR` | Where `results.json`, `reliability_report.md`, `reliability_report.html` are written. Default `./out`. Created by the CLI if missing. |
| `--calibration-path FILE` | Calibration file to reuse (if it provably matches) or create. Default `./calibration.json`. **Its parent directory must already exist.** |
| `--k-runs K` | Integer >= 2. Computing a calibration: default 5. Reusing one: omit it to inherit the calibration's K; a different value is a mismatch. |
| `--seed S` | Integer >= 0. Random if omitted (the CLI prints the seed it chose). If given, it is also compared with the calibration's recorded seed. |
| `--recalibrate` | Replace an existing calibration file. Needs the user's approval. |

`calibrate` (noise floor only): `--evaluator`, `--demo`, `--out FILE` (default `./calibration.json`), `--k-runs`, `--n-answers N` (>= 1), `--seed`, `--recalibrate`. It has **no `--answers`**: it always uses the bundled demo answers, so a calibration made this way is not valid for the user's own answers. Do not use it for audits; use `run`.

Hazards in the defaults (the skill always passes explicit paths so none of these can touch the user's files):

- `--report` defaults to `./out` and `--calibration-path` to `./calibration.json`, in the current directory. Either may already hold the user's earlier work.
- **If you omit both `--answers` and `--demo`, the CLI silently uses the bundled demo answers, whatever `--evaluator` says.** With a remote adapter that would send demo text to a remote service and record `dataset_source: demo`. Always pass `--answers DIR` explicitly for a run of the user's evaluator, and have the user confirm the directory (see SKILL.md).
- `--demo` together with any `--evaluator` runs the fixture evaluator.

## Reference answers (`--answers DIR`)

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

## Call estimate

Show this before any paid run, and call it an estimate.

| Part | Calls |
|---|---|
| New calibration | N × K |
| Reused calibration | 0 |
| Scoring the references | N |
| Scoring the variants | at most 4 × N (variants whose text did not change are skipped and not scored) |

Example: N = 12, K = 5, new calibration: 60 + 12 + at most 48 = at most 120 calls. The actual fixture run recorded `calibration=60, reference_scoring=12, variant_scoring=48` (total 120). A call that raises still counts, because it reached the evaluator.

Money is not derivable from these counts: it depends on tokens per call, the provider's pricing and any retries performed by the provider or the API client (the harness itself does not retry). Give a currency amount only if the user supplies the pricing. `preflight.py` prints the same estimate.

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

## Custom evaluator adapters (documentation only)

The CLI knows exactly one evaluator, `fixture`. There is **no plugin discovery, entry point, config file or `--evaluator path.to.Class` option**. Auditing anything else means modifying the EvalHarness source checkout, which is a project modification: propose the exact diff and wait for explicit approval before writing anything. Never alter the user's own evaluator, rubric or data.

An adapter must provide:

- `name` (str): letters, digits and `. _ + -` with single spaces, up to 64 characters, starting with a letter or digit; it must not look like a URL, path or credential.
- `evaluate(answer) -> EvalResult`: one score per criterion, for exactly `understanding`, `structure`, `facts`, `depth`, each a number from 0 to 10. Invalid output is rejected, never clipped.
- optional `identity`: a `dict[str, str]` of lower_snake_case keys (not credential-like) to short labels (no URLs, paths, key=value pairs or credentials). It is what calibration compatibility compares, so include whatever changes the evaluator's behaviour (model id, prompt hash, settings). Without it, only the name is compared.
- optional `seedable = True`, only if a seed truly makes its scores repeatable.

To make `--evaluator NAME` work, a branch for `NAME` must be added by hand to `get_evaluator()` in `evalharness/evaluators/__init__.py` of the checkout (it is a plain `if` chain). The adapter must not log prompts, answers or credentials, and must not retry silently. Its calls count and may cost money, so the same approvals and call estimate apply as for any paid or remote evaluator. This guide and the skill's tests cover the fixture workflow only; an adapter you add is not covered. Run the fixture workflow first to confirm the installation.
