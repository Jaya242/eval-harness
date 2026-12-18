# `results.json`

Written by every run into `--report DIR/results.json`: one validated, versioned record with a
`content_sha256` checksum (it guards against accidental change, not tampering). It contains
no answer text, no secrets, no paths. Load it with the package's own validator:

```python
from evalharness.results import RunResults
r = RunResults.from_json(open("out/results.json", encoding="utf-8").read())
assert r.verify_content_sha256()
```

Top level (all pydantic models in `evalharness/results.py`, whose module docstring is the
authoritative schema description; `schema_version` is `1` and only breaking changes bump it):

| Key | Contents |
|---|---|
| `schema_version`, `kind`, `status` | `completed` or `failed`. A failed run has partial data and a safe `errors` list (stage, category, exception type, ids, never messages) |
| `experiment` | evaluator name and identity, K, N, dataset fingerprint, criteria, seed, harness and Python versions |
| `run` | seed and whether you set it, target recall, `dataset_source` (`demo` or `directory`, never a path) |
| `calibration`, `rubric` | σ and ε per criterion; the rubric |
| `references`, `perturbations`, `items` | per-answer and per-variant records: scores, deltas, outcomes |
| `summary`, `metrics` | counts (scored, skipped, failed) and the headline metrics, each `null`/undefined when the data cannot support it |
| `warnings` | machine-readable warning codes |
| `execution` | **volatile, excluded from the checksum**: timestamp, duration, calibration `computed`/`loaded`, `evaluator_calls` per kind, and `cost` |
| `content_sha256` | checksum of everything except `execution` |

`execution.cost` (added without a version bump; absent in older files):
`planned_calls`, `makes_external_calls`, and either all of `estimated_amount`, `currency`,
`basis` (the evaluator's own pre-run estimate, **not a bill**) or none (cost unknown), plus
`approval`: `not_required`, `confirmed` (interactive yes) or `confirmed_by_flag` (`--yes`), and
`unknown_cost_accepted` (true only when a billable evaluator gave no estimate and
`--accept-unknown-cost` was passed).
Counts of completed vs failed evaluations are in `summary`; observed values, derived metrics,
warnings and failures are separate keys, and a metric that cannot be computed is absent, never zero.
