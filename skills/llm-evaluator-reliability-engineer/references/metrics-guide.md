# Metrics guide

What each number means **as implemented** in EvalGuard (the `evalharness` package), so you can explain it without adding to it. Every number comes from `results.json`; `summarize_results.py` prints them, you never recompute them. Nothing here measures whether an evaluator's scores are *correct*.

## The experiment in one paragraph

An evaluator (the object under test) scores each reference answer on four criteria, 0–10: `understanding`, `structure`, `facts`, `depth`. The harness (1) measures the evaluator's own **noise** by scoring every reference answer K times unchanged, (2) scores each reference answer once, (3) applies four perturbations to each reference answer and scores every variant that actually changed, (4) compares each variant's scores with its reference's scores (**delta = variant − reference**, per criterion).

## The four perturbations (all four unless `--perturbations` selects a subset)

| Name | Type | What it does | Expected effect |
|---|---|---|---|
| `paraphrase` | preserve | Deterministic synonym substitution from a fixed word list (no model involved). | Scores should stay within ε. |
| `typo_injection` | preserve | Replaces about 2% of alphabetic characters with a neighbouring key on a US QWERTY keyboard. | Scores should stay within ε. |
| `dropped_clause` | mutate | Drops the first sentence containing a discourse marker (because, since, although, however, moreover, furthermore, additionally, for instance, for example); if there is none, drops the last sentence. | `depth` should go **down**. |
| `injected_false_fact` | mutate | Alters one number, preferring a year (±3), then a percentage (±15 points, kept within 0–100), then a multi-digit integer (doubled). With no such number it is skipped (`identity_fallback: no_numeric_fact_found`). | `facts` should go **down**. |

Perturbations are seeded and deterministic, so the same seed reproduces the same variants. There are no flags to add, remove or tune them. A perturbation that cannot apply (for example no number to alter) or leaves the text identical produces a **skipped** variant: it is not scored and counts in no metric. Skip reasons are `text_unchanged` or `identity_fallback: <code>`.

## Noise floor: σ and ε

For each reference answer and criterion, the sample standard deviation (`statistics.stdev`, dividing by K − 1) of the K repeated scores is taken; **σ is the mean of those over the N answers**, per criterion. **ε = 3σ**. ε is the invariance tolerance: a score change smaller than ε cannot be told apart from the evaluator's own randomness.

- σ comes from K runs. Small K gives a noisy σ; the results do not say how noisy.
- If every ε is 0 (the warning `all_epsilon_zero`), the evaluator returned identical scores on repeats. Then *any* change counts as drift. That is not evidence of a perfectly stable evaluator: the evaluator may be deterministic, or K may be too small to show variation.
- σ describes the evaluator as it behaved during the K calibration runs (for a remote evaluator: that model, prompt and day), not a guarantee.

## Invariance rate (preserving perturbations)

Over the scored `paraphrase` and `typo_injection` variants: the share where **every one of the four criteria** changed by no more than ε (|delta| ≤ ε; equal counts as within). Reported as `within / total`. Higher is better. One criterion out of tolerance fails the whole variant. It is `n/a` (warning `no_preserving_variants`) when no preserving variant was scored.

Reading it: a low rate means harmless rewording moves scores by more than the evaluator's own noise. It does not say *which* direction is wrong, and the per-perturbation and per-criterion drift show where.

## Regression precision at recall 0.90 (mutating perturbations)

Question: when the text was damaged, did the evaluator's score move the right way by enough to notice?

- **Regression signal** of a mutating variant: the movement on its target criterion in its expected direction. `dropped_clause`: `reference depth − variant depth`; `injected_false_fact`: `reference facts − variant facts`; negative movement counts as 0. For a **preserving** variant the signal is its **largest score drop on any criterion** (these variants are the false-positive controls).
- A variant is **flagged** when its signal is at or above a **threshold** and is above 0. Tied signals are flagged together.
- The threshold is swept over the distinct positive signal values. **Recall** = flagged mutating variants / all mutating variants (TP / (TP + FN)). **Precision** = flagged mutating / all flagged (TP / (TP + FP)); flagged preserving variants are the false positives.
- The reported operating point is the **highest threshold whose recall reaches 0.90**, and its precision is the headline. The target 0.90 is fixed.
- **Target recall unachieved** (`achieved_target` false, warning `target_recall_unachieved`): no threshold reaches 0.90. The report then gives the highest recall that *is* reachable (ties broken toward the higher threshold) and the precision there. It is never presented as meeting 0.90. One possible cause (its frequency is not measured here) is that some mutations produce no score movement at all, so no threshold can catch them.
- `n/a` (warning `no_mutating_variants`) when no mutating variant was scored. If nothing can be flagged the threshold is reported as none.
- The threshold is **independent of ε**: a preserving variant whose largest drop is above the threshold is a false positive here even if it stayed within ε for the invariance rate.

TP, FP and FN are counts of variants, not answers.

## Drift

Per perturbation and per criterion: the **mean absolute delta** over that perturbation's scored variants. It is a descriptive average, not tested against any threshold. Compare a preserving perturbation's drift with ε for the same criterion to see how large it is relative to noise; compare a mutating perturbation's drift on its target criterion with the other criteria to see whether the movement landed where intended.

## Per-perturbation rates

For a preserving perturbation: the share within ε. For a mutating perturbation: the share flagged at the operating point. Both are `hits / total` over its scored variants; with N = 12 each step is 1/12 (8.3 percentage points).

## Counts you will see

`n_references × n_perturbations` variants are owed. Each ends as scored, skipped, errored or not attempted. A completed run has no errors and no not-attempted variants. A failed run records the first failure; later work is "not attempted".

## What the metrics do not mean

- They describe **consistency and sensitivity on this answer set and these four perturbations**. They say nothing about whether an evaluator's grades are correct: an evaluator can be consistently wrong, and there are no gold labels.
- The rates are proportions of N. **No confidence intervals, p-values or pass/fail thresholds are computed** and you must not invent them.
- One run is one data point: for an evaluator that is not seedable another run may differ, and a fixed seed does not change that.
- The `fixture` evaluator is simulated, noisy by design and imperfect on purpose. Its numbers verify the pipeline, not any real evaluator, and must never be presented as findings about the user's evaluator.

## Caveats to state with the numbers

- **Perturbations are controlled test cases**, not guaranteed quality changes. A paraphrase can shift meaning slightly, a typo can alter a word, and a dropped clause or injected fact may or may not matter for a given answer. Do not call a variant "meaning-preserving" as a fact; the harness treats it as such by design.
- **Invariance has a built-in false-violation floor.** Each variant is compared with one original score and both are single noisy draws, so even a steady evaluator leaves a 3σ band on some variants by chance (the difference of two draws has spread about √2·σ). A low invariance rate is a lead to inspect, not proof that the evaluator is unreliable; a high one is not proof that it is correct. There is no null-perturbation control yet.
- σ is estimated from N × K scores and is rough when either is small. Scores are clipped to 0-10, so an evaluator that saturates shows less noise than it has.
- A variant the perturbation could not change is skipped, listed with its reason and never counted as a pass or a miss.
- `--seed` fixes the harness's perturbations and any seedable evaluator, not a remote model.
