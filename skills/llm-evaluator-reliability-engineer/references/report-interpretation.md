# Report interpretation

How to read the artifacts of a run, what you must say, what you must never say, and how to turn numbers into recommendations. Metric definitions are in `metrics-guide.md`; failures and exit codes are in `troubleshooting.md`.

## The artifacts

A successful `run` leaves these in the `--report` directory, plus the calibration file you named:

| File | What it is | Use it for |
|---|---|---|
| `results.json` | The single record of the run: status, experiment (evaluator, K, N, answer fingerprint), seed, rubric, calibration reference and noise floor, per-reference and per-variant scores and deltas, metrics, warnings, safe error records, execution metadata, and a `content_sha256` checksum. It stores **no answer or variant text, no paths, and no exception messages**. | The source of truth. Read it only through `summarize_results.py`. |
| `reliability_report.md` | Human-readable report rendered from that same record (headline numbers, how to read them, provenance, variants and operating point, noise floor, per-perturbation breakdown, drift heatmap, skipped variants, top failure modes). | Showing the user a report. |
| `reliability_report.html` | The same record as a single self-contained page (charts, heatmap, scatter plots). It makes no external requests. | Opening in a browser. |
| the calibration file | The noise floor and the experiment it was measured on. | Reuse by a later run with the same evaluator, K and answers. |

Reports are rendered from the record only after a run completes; a failed run has **no** reports. Reference ids (answer file stems) and perturbation names do appear in all of them.

## Reading order

1. Run `summarize_results.py` on `results.json` and check its exit code (table in `troubleshooting.md`). Only exit 0 means "completed and checksum verified".
2. Take every number from that output. Do not recompute, round or reinterpret them.
3. Open the Markdown report if the user wants the narrative or the top failure modes, and the HTML report for the charts.

## What the summarizer's sections mean

- **Checksum-verified content**: evaluator and identity, dataset (demo or directory), N, K, seed, calibration reference hash, rubric, and the content hash. Covered by `content_sha256`.
- **Stored, NOT covered by the checksum**: calibration source (computed or loaded), evaluator call counts, generated time and duration, and the harness and Python versions. The checksum deliberately excludes the `execution` block and those two version fields, so they are shown as stored and an edit to any of them would not be detected. **Always relay this distinction** when you quote any of these values, and say they are unverified.
- Below the line "Everything below this line ... is derived from checksum-covered content": variants, headline metrics, warnings, noise floor, per-perturbation summaries, skipped-variant reasons.
- **Labels notice**: names and ids are shown as stored, escaped, with obvious paths and URLs hidden. A relative path with no file extension (`dir/sub`) cannot be told from a model id such as `org/model-v2` and is shown. **Always relay this notice** and ask the user to review the labels before they share the output.
- **"Not verified here"**: the script does not see the CLI exit code, does not check that both reports exist, and cannot tell that the file belongs to the run you just launched (compare "Generated" with the run time). You must check those yourself.
- A checksum guards against accidental change, not tampering, and it does not prove the run happened where or when it claims.

## What you must state with every interpretation

- The numbers describe **consistency and sensitivity** on this answer set and these four perturbations, **not correctness**. A stable evaluator can be consistently wrong.
- **N is the sample size.** No confidence intervals, significance tests or passing thresholds exist; do not invent them.
- **One run is one data point.** An evaluator that is not seedable can differ on the next run.
- Whether the target recall of 0.90 was achieved, and if not, the recall that was reachable and the precision there.
- The cost shown (planned calls, the evaluator's own pre-run estimate and its basis, and how the run was approved) is an estimate, not a bill. If it says the cost was unknown, say so; never read unknown as zero. If it says the run was allowed with `--accept-unknown-cost`, report that the user accepted an unknown cost.
- Perturbations are controlled test cases, and an invariance miss can come from chance as well as from the evaluator (see the metrics guide).
- If the run used `--demo` or the `fixture` evaluator: the numbers verify only that the harness and its artifact pipeline work. They say nothing about the user's evaluator, credentials, rubric or data.
- Where calibration came from (`computed` or `loaded`), K, N and the seed, and, if the evaluator is not seedable, that a seed does not make it repeatable.

## Never say

- That the evaluator "passes", "is reliable", "is accurate", "is safe to deploy" or "can be trusted", or the opposite. Give no verdict.
- That a rate is "good" or "bad" against a threshold you made up.
- That a difference between two runs or evaluators is significant, unless the user supplies their own criterion.
- That an exit code or a file's existence means success. Success needs exit code 0, a summarizer exit code 0, and all three artifacts present.
- Anything about causes as if it were observed. Causes are hypotheses.

## Writing the findings: Observed, Hypothesis, Next step

Keep three things apart and cite the number behind each claim.

- **Observed**: a value from the summarizer ("invariance 15/24 = 62.5%"; "`dropped_clause` flagged 8/12").
- **Hypothesis**: a possible explanation, labelled untested ("`paraphrase` drift on `depth` averages 0.5975 against ε 0.8243, yet 5 of 12 paraphrase variants left tolerance on at least one criterion; one untested possibility is that scores react to word choice on a few answers"). Averages hide individual variants, so say which you are quoting.
- **Suggested next step**: something the user can do, with the evidence it rests on.

Recommendation patterns, each only when its number supports it:

| If you observe | You may suggest |
|---|---|
| Invariance well below 100% and one criterion's drift on `paraphrase` or `typo_injection` is large relative to its ε | Look at how that criterion is worded in the rubric or prompt; re-run with a larger K to check ε is not too tight |
| `target_recall_unachieved` | Say that no threshold reached 0.90 on this set. Two possibilities, neither established: the evaluator missed meaning-changing damage, or the test set has too few detectable mutations (for example many skipped variants). Check which mutating perturbation has the lowest flag rate and how many variants were skipped; consider more answers where it applies |
| A mutating perturbation's flag rate low while its target criterion's drift is small | The evaluator barely moved that criterion; compare with the other criteria in the heatmap before suggesting a rubric review |
| Many skipped variants | The perturbation could not apply to many answers (for example no number to alter); more varied answers may help; name the skip reasons |
| `all_epsilon_zero` | State that the noise floor measured nothing; try a larger K or check whether the evaluator is deterministic; do not call it stable |
| Small N or K | Say the evidence is thin; suggest more reference answers or a larger K before drawing conclusions |
| Comparing two evaluator versions | Only under the same seed, K and answers, and as two data points, not a test |

A run with `completed` status and no warnings is still only a measurement. Do not add recommendations the numbers do not support.

## Failed and invalid results

- Exit 1 from the summarizer is a **failed run**: report progress and the recorded error (stage, category, exception type, ids) and that the cause cannot be read from the file because exception messages are never stored. There are no metrics and no findings. Reports in that directory belong to an earlier run.
- Exit 3, 4, 5 or 6 means no results can be presented. Say what was refused (see `troubleshooting.md`) and do not read the file by other means to work around it.
