# Troubleshooting

Exit codes, what the messages mean, and the safe next step. General rules: run an experiment **once**; report a failure instead of retrying, especially a paid one; never delete, move, overwrite or hand-edit files to get past an error; never run `--recalibrate` without the user's approval; do not paste tracebacks, environment values or full local paths to the user (paraphrase them).

## Exit codes

**`evalharness` CLI**

| Exit | Meaning |
|---|---|
| 0 | The command finished. For `run`, still check the summarizer and the three artifacts. |
| 1 | A handled failure: bad path or input, incompatible calibration, unknown evaluator, or a failed experiment. The message is one line, with no traceback. |
| 2 | Usage error: an invalid option value (for example `--k-runs 1`) or an unknown command or option. |

**`scripts/preflight.py`**: 0 no FAIL found (not a guarantee; read every WARN), 1 at least one FAIL, 2 usage error.

**`scripts/summarize_results.py`** (the exit code is also printed on its last line):

| Exit | Meaning | What to do |
|---|---|---|
| 0 | Completed run, schema valid, checksum matches | Present the findings, relaying the "Stored, NOT covered" and labels notices |
| 1 | **Failed run**, valid and checksum-verified: progress and error records only | Report it as a failed run: no metrics, no findings |
| 2 | Usage error | Pass exactly one path to a `results.json` file |
| 3 | The file cannot be used: missing, a directory, not a regular file, a symlink as the file or as **any parent directory**, unreadable, empty, or over the 32 MiB limit | Fix the path; do not read the file another way |
| 4 | Not a results file this version supports: not JSON, not UTF-8, wrong `kind`, a newer `schema_version`, or it fails validation | Say which; for a newer schema, use the harness version that wrote it |
| 5 | Checksum does not match the content | Do not trust or present any number from it; it may have been edited or written by a different version |
| 6 | `evalharness` cannot be imported by this interpreter | Use the interpreter of the environment where it is installed; do not install anything without approval |

For exits 3 to 6 the summarizer prints no results. Symlink rules: a symlink anywhere in the path you type is refused. A working directory or its ancestors reached through a symlink are not examined (they are not part of the typed path), and on macOS the system's own `/tmp`, `/var` and `/etc` aliases are accepted. Give the real path.

## Situations

| What you see | What it means | Safe next step |
|---|---|---|
| `evalharness: command not found` | The executable is not on `PATH` (it may be in the environment's `bin`) | Use `<python> -m evalharness ...` with the interpreter preflight reported |
| Preflight FAIL: `evalharness is not installed` or summarizer exit 6 | Wrong interpreter or not installed | Ask the user; propose a named environment and the exact install command (`pip install "git+https://github.com/Jaya242/eval-harness@v0.1.0"`, or a local checkout path); wait for approval |
| `Error: [Errno 2] No such file or directory: ...` mentioning a temp file next to the calibration path, **after** the calibration table | The calibration file's **parent directory did not exist**. The CLI only finds out when saving, after the whole calibration was computed (paid calls, for a remote evaluator) | Create the directory *before* running; preflight FAILs on it. Nothing else was written (the report directory was not created either) |
| `Calibration is incompatible with this run:` followed by `calibration has X, this run has Y` lines | The file does not match the evaluator, K, N, answers, criteria or seed. The file was not modified | Do not pass `--recalibrate`. Ask the user: use a new directory, match K and answers, or approve replacement |
| `Calibration file ... already exists and was not modified` | (`calibrate` command) the file exists | Ask; `--recalibrate` replaces it |
| `'...results.json' already exists and is not a results file written by this version of EvalGuard (evalharness), so it was not modified` | The report directory holds a file of that name that is not a results file | Nothing was run or written. Choose another `--report` directory; do not delete it |
| `Answer directory not found` / `No .txt files found` / `is not valid UTF-8` / `is empty` | An answers problem, reported only after the run started | Fix or ask for the input; preflight checks these first |
| `Unknown evaluator: NAME. Use 'fixture' or 'module:ClassName'.` | The name is neither `fixture` nor a `module:ClassName` | Ask what the user meant; do not fall back to `--demo` and present it as an audit of the user's evaluator |
| `Module 'x' was not found` / `has no attribute 'Cls'` / `is not a class` / `has no evaluate(self, item) method` / `Importing ... raised <Type>` / `Constructing ... raised <Type>` | The `module:ClassName` could not be loaded. Nothing was run. Import and constructor messages are withheld because they can contain credentials | Run from the directory that holds the module; check the class name, that the constructor takes no arguments (or only `seed=`), and that `name` and `identity` are plain short labels. The user fixes their code; do not edit it without approval |
| `Not approved. No evaluator calls were made.` | The user declined the call-count prompt, or there was no input | Zero calls were made. Ask whether to proceed; do not add `--yes` yourself |
| `Refused: this evaluator may make billable calls and gave no cost estimate` | Unknown cost, no override. Zero calls were made | Explain that unknown is not free. The user may add `estimate_cost` to the evaluator, or decide to accept the unknown cost with `--accept-unknown-cost`; never add it yourself |
| `Choose one dataset source` | More than one of `--demo`, `--dataset`, `--answers` | Pass exactly one |
| `items.jsonl line N: ...` | A dataset error naming the line and field (never the answer text) | Fix or ask for the data |
| `The evaluator's estimate_cost raised <Type>` | The evaluator's cost method is broken; nothing was run | The user fixes the evaluator |
| `Error: unexpected <Type>. Exception details are withheld` | An unexpected failure; details are hidden on purpose because they can contain model output or credentials | Report the type only |
| `Experiment failed during <stage> (<category>: <Type>) ...; k of n variants were scored` | The run failed after the experiment started. Stages: `reference_scoring`, `perturbation_apply`, `variant_scoring`. Categories: `evaluator_raised`, `invalid_evaluator_output`, `perturbation_failed`, `unexpected_error`. Messages are never stored, so the cause is not readable | A partial `results.json` (status `failed`) is written and **no reports**. Run the summarizer (exit 1), report the error record, ask before any rerun |
| `Previous completed results kept; partial results not saved.` | The run failed, but the report directory already held a **completed** `results.json`, which a failed run never replaces | **That `results.json` is an older run.** The summarizer would exit 0 on it. Rely on the CLI exit code (1) and the "Generated" time, and use a fresh directory per run |
| `results.json was written (..., status: completed) but the Markdown report could not be generated` (or the HTML report) | The experiment completed and `results.json` is valid, but a report is missing; exit 1 | Report exactly which of the three artifacts exist; the run is not a success by the skill's definition. Do not hand-write a report |
| `Existing reliability_report.md is from an earlier run and was not updated` | A failed run left older reports in the directory | Do not present them as this run's |

## After any failure

1. Record the exit code and the one-line message (paraphrased).
2. Run the summarizer on `results.json` if it exists; its exit code tells you what is there.
3. List which of `results.json`, `reliability_report.md`, `reliability_report.html` exist.
4. Say the run did not succeed, say what is known and unknown, and ask the user how to proceed. Do not rerun, do not clean up, do not edit the calibration or results files.

CLI messages can contain local paths (for example the temp-file path above). Do not copy them into text the user may share. The summarizer never prints the input's directory, only its base name.
