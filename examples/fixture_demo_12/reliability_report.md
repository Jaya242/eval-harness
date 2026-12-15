# Reliability Report — evaluator: `fixture`

Generated: 2026-12-12T21:34:13+00:00

> **Illustrative example, not a benchmark.** This is one stochastic run of the `fixture` evaluator on the 12 bundled demo answers. The fixture adds random noise on every call and the CLI derives perturbation seeds from Python's `hash()`, so re-running gives different numbers. It says nothing about any production evaluator. (This note was added by hand after the report was generated; everything below it is unedited tool output.)

## Headline numbers

- **Invariance rate**: 70.8%  (17/24 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: **unachieved on this test set**. Max achievable recall = 0.42, precision at that operating point = 32.3% (TP = 10, FP = 21, FN = 14). Interpretation: the evaluator misses too many true regressions to hit 90% recall. Either the test set has too few detectable mutations, or the evaluator has a real recall problem.

## Variants and operating point

- Meaning-preserving variants scored: 24
- Meaning-changing variants scored: 24
- Skipped no-op variants: 0 (see **Skipped variants** below)
- Operating point: threshold = 0.09; TP = 10, FP = 21, FN = 14; precision = 32.3%, recall = 0.42
- TP = meaning-changing variants flagged; FP = meaning-preserving variants flagged; FN = meaning-changing variants not flagged.

## Noise floor (calibration)

Calibrated on **12 answers × 5 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.275 | 0.824 |
| structure | 0.326 | 0.978 |
| facts | 0.337 | 1.012 |
| depth | 0.268 | 0.805 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 75.0%
- `typo_injection`: 66.7%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.09):

- `dropped_clause`: 58.3%
- `injected_false_fact`: 25.0%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.35 | 1.38 | 0.77 | 0.62 |
| `injected_false_fact` | 0.31 | 0.28 | 0.34 | 0.35 |
| `paraphrase` | 0.35 | 0.49 | 0.40 | 0.51 |
| `typo_injection` | 0.29 | 0.40 | 0.32 | 0.66 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Skipped variants

_No variants were skipped._

## Top failure modes

### 1. Evaluator MISSED regression on `facts` under semantic-mutating `injected_false_fact` — observed 9×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `injected_false_fact`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.59 | 4.89 | -0.70 |
| structure | 7.74 | 7.23 | -0.51 |
| facts | 6.66 | 7.16 | +0.50 |
| depth | 5.89 | 6.22 | +0.33 |

### 2. Evaluator MISSED regression on `depth` under semantic-mutating `dropped_clause` — observed 5×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `dropped_clause`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.59 | 6.00 | +0.41 |
| structure | 7.74 | 6.06 | -1.68 |
| facts | 6.66 | 6.39 | -0.27 |
| depth | 5.89 | 6.29 | +0.40 |

### 3. Evaluator drifted on `depth` under semantic-preserving `typo_injection` (Δ=-1.09) — observed 1×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.59 | 5.23 | -0.36 |
| structure | 7.74 | 8.27 | +0.53 |
| facts | 6.66 | 6.25 | -0.41 |
| depth | 5.89 | 4.80 | -1.09 |

### 4. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-1.24) — observed 1×

**Reference answer id:** `gs3-economy-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.54 | 5.46 | -0.08 |
| structure | 8.02 | 7.57 | -0.45 |
| facts | 7.70 | 7.20 | -0.50 |
| depth | 6.21 | 4.97 | -1.24 |

### 5. Evaluator drifted on `facts` under semantic-preserving `paraphrase` (Δ=+1.30) — observed 1×

**Reference answer id:** `gs2-governance-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.57 | 5.09 | -0.48 |
| structure | 7.38 | 7.71 | +0.33 |
| facts | 6.18 | 7.48 | +1.30 |
| depth | 5.52 | 5.17 | -0.35 |
