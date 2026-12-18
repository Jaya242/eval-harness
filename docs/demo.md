# Demo guide

Two demos. Do the free one first.

## A. Free local demo (no key, no cost)

This uses `local_demo_evaluator.py`, a **local demonstration fixture**. It is a text-heuristic
scorer with noise, not an LLM. Say so in the video: it shows how EvalGuard works, not how
reliable any real grader is.

```bash
cd examples/byo_evaluator
cat dataset/items.jsonl | head -2              # 1. the dataset
sed -n 1,60p local_demo_evaluator.py           # 2. a custom evaluator
evalharness run --help                         # 3. the CLI

evalharness run --dataset dataset \
  --evaluator local_demo_evaluator:LocalDemoEvaluator \
  --seed 7 --k-runs 3 \
  --calibration-path /tmp/eg-cal.json --report /tmp/eg-out
open /tmp/eg-out/reliability_report.html       # macOS; or open the .md / results.json
```

What the run shows: the plan (35 calls: 15 repeated calibration scorings, 5 originals, 15
scored perturbed variants; 5 variants left unchanged and skipped), the noise floor (σ, ε),
the invariance rate, regression detection with TP/FP/FN, and the three reports.

## B. Real LLM judge (your key, your cost)

Nothing below has been run by the author: it needs your credentials and spends your money.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install . anthropic                      # anthropic is only for this example
export ANTHROPIC_API_KEY=...                 # type it in YOUR shell; never in chat or a file
export EVALGUARD_JUDGE_MODEL=<judge model id from your provider's list>
export EVALGUARD_PRICE_PER_CALL_USD=<your estimate, e.g. from the provider's price list>
cd examples/byo_evaluator

# 1. See the plan and cost first. Makes no calls.
evalharness run --dataset dataset --evaluator llm_evaluator_anthropic:AnthropicJudge \
  --seed 1 --k-runs 3 --estimate

# 2. Run it. EvalGuard asks "Make up to 35 evaluator calls?" and does nothing until you say y.
evalharness run --dataset dataset --evaluator llm_evaluator_anthropic:AnthropicJudge \
  --seed 1 --k-runs 3 --calibration-path ./real-cal.json --report ./real-out
```

For this dataset, K=3 and seed 1 the plan is 35 calls. The estimate is your price x 35. The
price variable is effectively required: with it unset the cost is unknown and the run is
refused unless you add `--accept-unknown-cost`. To use another provider, copy
`llm_evaluator_anthropic.py` and replace `_call_model` and the import.

Expect the real run to differ from run to run: a hosted model is not deterministic, which is
the thing being measured. Start the video recording **after** you have exported the key, and
do not `echo` it or `env | grep` while recording.

## How to use the findings

- Large σ (noise floor): scores are not repeatable. Lower the temperature if you can, average
  several calls per answer, or treat small score differences as meaningless.
- Low invariance rate: inspect the failing variants in the report. Is the grader reacting to
  surface wording or typos? Tighten the rubric or prompt, then re-measure.
- Regression recall unachieved: the grader misses real damage (a dropped clause, a false
  fact). Add the criterion to the prompt or give it a reference answer.
- A good result is not a certificate: it never shows the grades are *correct*.
