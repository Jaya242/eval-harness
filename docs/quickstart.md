# Quick start

Five minutes, no API key, no cost. This runs EvalGuard on a **local demonstration
evaluator** (simple text heuristics plus noise). It shows the workflow; it says nothing
about any real LLM grader.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .                      # from a clone of this repository
# or, without cloning (needs git):
# pip install "git+https://github.com/Jaya242/eval-harness@v0.1.0"
cd examples/byo_evaluator          # Python must be able to find local_demo_evaluator.py

evalharness run \
  --dataset dataset \
  --evaluator local_demo_evaluator:LocalDemoEvaluator \
  --seed 7 --k-runs 3 \
  --calibration-path ../../demo-cal.json --report ../../demo-out
```

You will see a **run plan** (how many evaluator calls, and that none are external), the noise
floor table, the invariance rate, the regression result, and three files in `demo-out/`:

| File | For |
|---|---|
| `results.json` | programs: the validated, checksummed record ([schema](results-schema.md)) |
| `reliability_report.md` | people: read it in any Markdown viewer |
| `reliability_report.html` | people: one self-contained page with charts, open in a browser |

Next:

- Read [metrics.md](metrics.md) to interpret the numbers.
- Replace the demo evaluator with yours: [custom-evaluator.md](custom-evaluator.md).
- Use your own answers: [dataset-format.md](dataset-format.md).
- Record a demo with a real LLM judge: [demo.md](demo.md).

There is also a built-in `fixture` evaluator (`evalharness run --demo`) used by the test
suite and the legacy docs. It is a local fixture, not an LLM.
