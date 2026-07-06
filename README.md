# EvalHarness

An open-source CLI for measuring the reliability of an AI answer-evaluator — noise floor, invariance rate, regression detection precision.

Not another evaluator. This is the harness you run *around* an evaluator to know whether it can be trusted before a change ships to students.

## The core idea

Any LLM-based grader is stochastic: two runs on the same input drift by some **σ** just from sampling noise. Before flagging any perturbation as "the evaluator noticed something," you need that noise floor. Then two questions become measurable:

1. **Invariance rate** — on perturbations that shouldn't change meaning (paraphrase, realistic typos), does the score stay within **ε = 3σ**? Higher is better.
2. **Regression detection precision @ recall = 0.9** — on perturbations that *should* change the score (dropped clause, injected false fact), at the threshold catching 90% of true regressions, what fraction of alerts are real?

Every perturbation carries an `expected_effect` tag (`PRESERVE` or `MUTATE`). The two metrics look at those groups separately. A harness that lumps them into one aggregate number can average away a real regression.

## Install and run

```bash
pip install -e .
python -m evalharness calibrate --demo             # noise-floor experiment, no API key
python -m evalharness run --demo --report ./out/   # full harness end-to-end
open ./out/reliability_report.md
```

For a real Claude-backed evaluator: `export ANTHROPIC_API_KEY=...` and drop `--demo`.

## What's shipped

- **4 perturbations**: `paraphrase`, `typo_injection` (preserving), `dropped_clause`, `injected_false_fact` (mutating). Deterministic given a seed.
- **2 evaluators**: `fixture` (demo, no API key), `superkalam` (Claude API adapter, live).
- **Plug-in architecture**: new perturbation / evaluator / rubric = one module + one registry line.
- **12-answer UPSC-style example** with a bundled report in `examples/superkalam_12/`.

## Worked failure example (from the demo run)

The fixture evaluator scores `gs3-economy-01` at `depth=6.10`. Under a **semantic-preserving** paraphrase, the same answer scores `depth=4.72` — a drop of **1.38**, well above ε=0.86. The evaluator has silently learned to score depth partly from surface phrasing rather than analytical content. That's the bug an invariance metric is designed to expose; a purely aggregate score would have averaged it away.

Apache-2.0.
