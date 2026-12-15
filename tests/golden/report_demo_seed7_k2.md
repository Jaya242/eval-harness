# Reliability Report — evaluator: `fixture`

Generated: 2026-12-15T10:01:12+00:00

## Headline numbers

- **Invariance rate**: 37.5%  (9/24 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: **unachieved on this test set**. Max achievable recall = 0.54, precision at that operating point = 36.1% (TP = 13, FP = 23, FN = 11). Interpretation: the evaluator misses too many true regressions to hit 90% recall. Either the test set has too few detectable mutations, or the evaluator has a real recall problem.

## Variants and operating point

- Meaning-preserving variants scored: 24
- Meaning-changing variants scored: 24
- Skipped no-op variants: 0 (see **Skipped variants** below)
- Operating point: threshold = 0.02; TP = 13, FP = 23, FN = 11; precision = 36.1%, recall = 0.54
- TP = meaning-changing variants flagged; FP = meaning-preserving variants flagged; FN = meaning-changing variants not flagged.

## Noise floor (calibration)

Calibrated on **12 answers × 2 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.293 | 0.879 |
| structure | 0.299 | 0.898 |
| facts | 0.100 | 0.301 |
| depth | 0.232 | 0.695 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 25.0%
- `typo_injection`: 50.0%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.02):

- `dropped_clause`: 66.7%
- `injected_false_fact`: 41.7%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.40 | 1.37 | 0.63 | 0.44 |
| `injected_false_fact` | 0.23 | 0.46 | 0.26 | 0.33 |
| `paraphrase` | 0.41 | 0.38 | 0.25 | 0.60 |
| `typo_injection` | 0.24 | 0.38 | 0.27 | 0.57 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Skipped variants

_No variants were skipped._

## Top failure modes

### 1. Evaluator MISSED regression on `facts` under semantic-mutating `injected_false_fact` — observed 7×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `injected_false_fact`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.18 | 5.22 | +0.04 |
| structure | 7.74 | 7.32 | -0.42 |
| facts | 6.69 | 6.90 | +0.21 |
| depth | 6.47 | 6.54 | +0.07 |

### 2. Evaluator MISSED regression on `depth` under semantic-mutating `dropped_clause` — observed 4×

**Reference answer id:** `gs3-economy-01`  
**Perturbation:** `dropped_clause`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.29 | 5.66 | +0.37 |
| structure | 6.92 | 5.96 | -0.96 |
| facts | 7.69 | 7.45 | -0.24 |
| depth | 5.34 | 5.55 | +0.21 |

### 3. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-0.93) — observed 1×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.18 | 6.05 | +0.87 |
| structure | 7.74 | 7.69 | -0.05 |
| facts | 6.69 | 6.56 | -0.13 |
| depth | 6.47 | 5.54 | -0.93 |

### 4. Evaluator drifted on `facts` under semantic-preserving `paraphrase` (Δ=+0.75) — observed 1×

**Reference answer id:** `gs3-economy-02`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.72 | 5.09 | -0.63 |
| structure | 7.26 | 7.43 | +0.17 |
| facts | 7.63 | 8.38 | +0.75 |
| depth | 6.17 | 5.91 | -0.26 |

### 5. Evaluator drifted on `facts` under semantic-preserving `typo_injection` (Δ=+0.76) — observed 1×

**Reference answer id:** `gs3-economy-02`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.72 | 5.77 | +0.05 |
| structure | 7.26 | 6.95 | -0.31 |
| facts | 7.63 | 8.39 | +0.76 |
| depth | 6.17 | 5.54 | -0.63 |
