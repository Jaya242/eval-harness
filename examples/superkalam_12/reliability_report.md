# Reliability Report — evaluator: `fixture`

Generated: 2026-12-12T20:48:04+00:00

## Headline numbers

- **Invariance rate**: 66.7%  (16/24 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: **unachieved on this test set**. Max achievable recall = 0.54, precision at that operating point = 39.4%. Interpretation: the evaluator misses too many true regressions to hit 90% recall. Either the test set has too few detectable mutations, or the evaluator has a real recall problem.

## Noise floor (calibration)

Calibrated on **12 answers × 5 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.316 | 0.948 |
| structure | 0.265 | 0.795 |
| facts | 0.278 | 0.835 |
| depth | 0.296 | 0.889 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 58.3%
- `typo_injection`: 75.0%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.02):

- `dropped_clause`: 75.0%
- `injected_false_fact`: 33.3%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.43 | 1.52 | 0.61 | 0.42 |
| `injected_false_fact` | 0.39 | 0.40 | 0.26 | 0.36 |
| `paraphrase` | 0.33 | 0.35 | 0.40 | 0.62 |
| `typo_injection` | 0.27 | 0.35 | 0.34 | 0.40 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Top failure modes

### 1. Evaluator MISSED regression on `facts` under semantic-mutating `injected_false_fact` — observed 8×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `injected_false_fact`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.33 | 5.59 | +0.26 |
| structure | 7.05 | 7.85 | +0.80 |
| facts | 6.54 | 7.11 | +0.57 |
| depth | 6.40 | 6.36 | -0.04 |

### 2. Evaluator MISSED regression on `depth` under semantic-mutating `dropped_clause` — observed 3×

**Reference answer id:** `gs3-economy-02`  
**Perturbation:** `dropped_clause`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.32 | 4.91 | -0.41 |
| structure | 7.03 | 6.17 | -0.86 |
| facts | 7.42 | 6.39 | -1.03 |
| depth | 5.89 | 6.71 | +0.82 |

### 3. Evaluator drifted on `structure` under semantic-preserving `typo_injection` (Δ=+1.10) — observed 1×

**Reference answer id:** `gs2-federalism-01`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 5.33 | 5.43 | +0.10 |
| structure | 7.05 | 8.15 | +1.10 |
| facts | 6.54 | 7.35 | +0.81 |
| depth | 6.40 | 6.67 | +0.27 |

### 4. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-1.44) — observed 1×

**Reference answer id:** `gs2-federalism-02`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 4.98 | 5.25 | +0.27 |
| structure | 7.42 | 7.75 | +0.33 |
| facts | 7.67 | 7.90 | +0.23 |
| depth | 5.87 | 4.43 | -1.44 |

### 5. Evaluator drifted on `structure` under semantic-preserving `typo_injection` (Δ=-0.80) — observed 1×

**Reference answer id:** `gs1-society-01`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 6.00 | 5.53 | -0.47 |
| structure | 8.10 | 7.30 | -0.80 |
| facts | 9.08 | 9.01 | -0.07 |
| depth | 5.02 | 5.22 | +0.20 |
