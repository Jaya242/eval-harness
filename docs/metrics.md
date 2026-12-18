# What EvalGuard measures, and what it does not

**Reliability is not correctness.** EvalGuard measures how *stable* and how *sensitive* your
evaluator is. An evaluator can be perfectly consistent and consistently wrong. Nothing here
shows that its grades are right; for that you need human-verified reference scores (not
supported yet).

## The three measurements

**1. Noise floor (σ).** Each answer is scored K times, unchanged. For each criterion σ is the
mean over answers of the sample standard deviation (n−1) of its K scores. It is how much the
evaluator disagrees with itself. The tolerance is **ε = 3σ** per criterion. *Does not mean:*
that the evaluator's average score is right, or that σ is precise: it is estimated from N×K
scores and is rough when N or K is small.

**2. Invariance rate.** Variants made by *meaning-preserving* perturbations (`paraphrase`,
`typo_injection`) pass if the score is within ε of the original on **all four** criteria.
The rate is passes ÷ scored variants (`n/a` if none). *Read it carefully:* each variant is
compared with **one** original score, and both are single noisy draws, so even a perfectly
steady evaluator leaves a 3σ band on some variants by chance (the difference of two draws has
spread √2·σ). A low rate is a prompt to inspect cases, not proof of unreliability. A high rate
is not proof of correctness. A perturbation is a *controlled test case*: a paraphrase can
shift meaning slightly and a typo can alter a word.

**3. Regression detection.** *Meaning-changing* perturbations (`dropped_clause` should lower
`depth`; `injected_false_fact` should lower `facts`) are the **positive** cases; the
meaning-preserving variants are the **negatives**. For each variant a *signal* is how far the
score moved in the expected direction (floored at 0; for negatives, the largest drop on any
criterion). Sweeping a threshold gives a flag/no-flag decision. **Recall** = flagged positives
÷ positives. **Precision** = flagged positives ÷ everything flagged. EvalGuard reports the
operating point with the *smallest recall that still reaches 0.90* (best precision). If no
threshold reaches 0.90 the report says **unachieved** and gives the best recall and its
precision; it never presents a miss as a success. With no scored positives, recall is
undefined and shown as `n/a`. Rates over few variants are coarse; no confidence intervals are computed.

## Variants that could not be made

If a perturbation cannot change an answer (one sentence to drop, no number to alter, no
synonym, no typo drawn), the variant is a **no-op**. It is **not scored**, not counted, and
listed in the report under *Skipped variants* with a reason. It is never counted as a pass or a miss.

## Other caveats

- Scores are clipped to 0-10 by the rubric; an evaluator that saturates at 10 shows less noise than it has.
- Results depend on the evaluator, dataset, perturbations and K. Different data, different numbers.
- Perturbations are English-oriented heuristics (synonym swaps, a discourse-marker list, numeric edits).
- The seed does not make a remote model deterministic.
- Statistical definitions are fixed: ε = 3σ and target recall 0.90 are not options.

See the README's *Understanding the metrics* for the exact tie-breaking and rounding rules.
