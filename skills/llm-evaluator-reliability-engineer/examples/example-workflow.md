# Example workflow: a complete fixture run

One annotated run of the whole workflow, offline and free, with the bundled demo answers and the simulated `fixture` evaluator. The output below was produced by the real tools (long lines are shortened with `...`). The numbers belong to **this demo only**; a different seed or K gives different values. They say nothing about any real evaluator.

Placeholders: `<skill-dir>` is the folder containing `SKILL.md`; `<python>` is the interpreter of the environment where `evalharness` is installed (here, a project virtual environment). Commands run from the project directory, so the relative paths below resolve correctly; if you do not know the working directory, establish the project root (never guess it) and use absolute paths instead. Where the skill folder is not on disk, write each script from the skill unchanged to a temporary file and run `<python> -I <temporary-script> <same arguments>` in place of `<python> <skill-dir>/scripts/<script>.py <same arguments>` (see "Paths" in `SKILL.md`).

## 1. Inspect (read-only)

The user asked: "check that evalharness works before I audit my judge". Nothing to inspect in their project is needed for a demo. The agent states: **confirmed**: the task is a harness check; **missing**: nothing for a demo.

## 2. Choose paths, create the directory, run preflight

Pick one new directory for everything this run writes, create it, then run preflight with the **final** paths. (Run before the directory exists, preflight correctly FAILs: "The parent directory of the calibration path ('runs/demo-seed7') does not exist ... Create the directory first.")

```bash
mkdir -p runs/demo-seed7
<python> <skill-dir>/scripts/preflight.py --demo --report runs/demo-seed7 --calibration-path runs/demo-seed7/calibration.json --k-runs 5
```

```
EvalGuard (evalharness) preflight (read-only: no files created or changed, no API calls)
[PASS] Python 3.14.7 meets the declared minimum 3.10 (declared, not a claim that this version was tested). ...
[PASS] evalharness 0.1.0 is installed for this interpreter.
[WARN] The `evalharness` command is not on PATH; use `python -m evalharness` with this interpreter instead.
[PASS] `evalharness run` is accessible and lists all 13 options this skill uses.
[PASS] `evalharness calibrate` is accessible and lists all 10 options this skill uses.
[PASS] Evaluator `fixture`: offline, no credentials, no remote calls. A fixture run checks the harness only, ...
[PASS] Using the bundled demo answers (N = 12).
[INFO] Estimated evaluator calls for N = 12, K = 5: new calibration 60 (0 if an existing compatible calibration is reused) + 12 scoring the references + at most 48 scoring variants. ...
[PASS] Report directory 'runs/demo-seed7' exists and its permissions allow writing.
[INFO] About 3922 MiB free on that volume; a permission check cannot guarantee enough space for the run.
[PASS] Calibration file 'runs/demo-seed7/calibration.json' does not exist and its parent directory is writable, ...
Result: 8 pass, 1 warning(s), 0 failure(s). No blocking problem found; ... Read every WARN.
Not checked: whether any credential is valid, network access, free disk space, ...
```

Exit 0, no FAIL. The one WARN is explained to the user and handled: the commands below use `python -m evalharness`. A demo run needs no approval beyond the user's request: it is free and offline, and writes only into the new directory.

## 3. Execute (once)

```bash
<python> -m evalharness run --demo --seed 7 --report runs/demo-seed7 --calibration-path runs/demo-seed7/calibration.json
```

```
Loaded 12 reference answers.
Run plan
  Evaluator calls: 120 (calibration 60, reference scoring 12, variant scoring 48). No automatic retries: a failed call is not repeated.
  External calls: none (the evaluator declares makes_external_calls = False).
  Estimated cost: 0.0000 USD — local deterministic fixture; no external API calls
No calibration found — running noise-floor experiment now.
      Noise floor for fixture (N=12, K=5)
 Criterion      σ (noise)  ε (3σ tolerance)
 understanding  0.321      0.963
 structure      0.293      0.878
 facts          0.229      0.688
 depth          0.275      0.824
Scored 48 perturbed variants.
Variants scored: 24 meaning-preserving, 24 meaning-changing; 0 skipped.
Invariance rate: 62.5% (15/24)
Regression recall = 0.90 NOT achieved. Max recall = 0.54, precision there = 36.1%
TP=13  FP=23  FN=11
✓ results written to runs/demo-seed7/results.json (status: completed)
✓ report written to runs/demo-seed7/reliability_report.md
✓ HTML report written to runs/demo-seed7/reliability_report.html
```

Exit code 0. (The console box-drawing is simplified here.)

## 4. Validate the artifacts (all three must hold)

1. The CLI exit code was 0.
2. All three files exist (check them yourself, not through the console):

```bash
ls runs/demo-seed7
# calibration.json  reliability_report.html  reliability_report.md  results.json
```

3. The summarizer verifies the record:

```bash
<python> <skill-dir>/scripts/summarize_results.py runs/demo-seed7/results.json
```

Its first line of substance and its last line:

```
STATUS: COMPLETED. Schema valid; the content checksum matches. The checksum covers the content under 'Checksum-verified content' and every metric below, not the 'Stored, NOT covered' fields.
...
exit code 0
```

Only now may the agent call the run successful. The agent has not read `results.json` any other way.

## 5. Relay the summary

Quote the numbers from the summarizer (not from the console):

```
Checksum-verified content (covered by content_sha256)
  Evaluator: fixture
    The fixture evaluator is simulated: it exercises the harness, not a real evaluator.
  Dataset: bundled demo answers (says nothing about your own answers); N = 12 reference answers; K = 5 runs per answer
  Seed: 7 (explicit)
  ...
Stored, NOT covered by the checksum (execution metadata and provenance; shown as stored, and an edit to any of it would not be detected)
  Calibration source: computed in this run
  Evaluator calls recorded: calibration=60, reference_scoring=12, variant_scoring=48 (total 120)
  Generated: 2026-12-15T20:18:01+00:00; duration 0.0 s
  Harness version: 0.1.0; Python version: 3.14.7
  Cost and approval: 120 planned calls; estimated 0.0000 USD before the run (local deterministic fixture; no external API calls); an estimate, not a bill; approval not_required

Everything below this line (variants, headline metrics, warnings, ...) is derived from checksum-covered content.
Variants: 12 reference(s) x 4 perturbation(s) = 48 variants: scored 48, skipped 0, errors 0, not attempted 0
  Invariance rate: 15/24 = 62.5% meaning-preserving variants within epsilon on all criteria
  Regression precision at recall 0.90: 36.1% (achieved recall 0.54, threshold 0.0200; TP=13, FP=23, FN=11)
  Target recall: NOT achieved on this test set (precision above is at the best recall reachable)
  paraphrase [preserve] ... rate 7/12 = 58.3% ...
  typo_injection [preserve] ... rate 8/12 = 66.7% ...
  dropped_clause [mutate, down on depth] ... rate 8/12 = 66.7% ...
  injected_false_fact [mutate, down on facts] ... rate 5/12 = 41.7% ...
```

What the agent tells the user, in the required shape:

- **Confirmed (this is what the demo shows):** the harness is installed, the run completed, `results.json` passed schema and checksum verification, and the Markdown and HTML reports were written. Those are the only conclusions the demo supports.
- **Not shown:** anything about the user's evaluator, credentials, rubric or data. The `fixture` evaluator is simulated and imperfect on purpose, so its 62.5% invariance and unachieved 0.90 recall are properties of the fixture, not findings.
- **Caveats to relay verbatim in substance:** the calibration source, call counts, generated time, duration and the two version labels are stored values *not* covered by the checksum; labels (ids, names) are shown as stored and the user should review them before sharing the output; N = 12 is a small sample, no confidence intervals exist, and one run is one data point; the summarizer cannot see the CLI exit code or the report files, which the agent checked itself.
- **Next step (suggested, not done):** to audit a real evaluator, collect the user's reference answers, confirm the dataset, run `--estimate` and show its exact call count and cost estimate, and get explicit approval before any live run (an unknown cost is refused unless the user chooses `--accept-unknown-cost`).

## 6. What would have changed the outcome

| Situation | Behaviour |
|---|---|
| Directory not created before preflight | Preflight FAIL; create it, rerun preflight |
| `runs/demo-seed7` already held a `results.json` | Preflight WARN; the agent chooses another directory or asks. It never overwrites |
| Exit code 1 from `run` | The agent runs the summarizer: exit 1 means a failed run with partial results and no reports. It reports that and asks before any rerun (see `references/troubleshooting.md`) |
| Summarizer exit 5 | Checksum mismatch: no numbers are presented |
| The skill folder is not on disk | Write each script unchanged to a temporary file, run `<python> -I <temporary-script> <same arguments>`, remove the file; use absolute project paths if the working directory is unknown |
| A custom `module:ClassName` evaluator instead of `fixture` (advanced; not covered by this example) | Same steps, plus: confirm `--dataset` explicitly (omitting it would run the demo answers instead of the user's), confirm the user wrote or reviewed the evaluator (it runs in-process, unsandboxed), run `--estimate` and show the exact call count and cost, and get approval before any call. A cost the evaluator cannot estimate is refused unless the user accepts it |
