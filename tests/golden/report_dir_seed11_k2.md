# Reliability Report — evaluator: `fixture`

Generated: 2026-12-15T10:01:12+00:00

## Headline numbers

- **Invariance rate**: 50.0%  (3/6 semantic-preserving variants stayed within epsilon on all criteria)
- **Regression detection precision @ recall = 0.90**: 37.5%  (achieved recall = 1.00, threshold = 0.57; TP = 3, FP = 5, FN = 0)

## Variants and operating point

- Meaning-preserving variants scored: 6
- Meaning-changing variants scored: 3
- Skipped no-op variants: 3 (see **Skipped variants** below)
- Operating point: threshold = 0.57; TP = 3, FP = 5, FN = 0; precision = 37.5%, recall = 1.00
- TP = meaning-changing variants flagged; FP = meaning-preserving variants flagged; FN = meaning-changing variants not flagged.

## Noise floor (calibration)

Calibrated on **3 answers × 2 runs each**.  Epsilon = 3σ per criterion.  Any drift within epsilon on a semantic-preserving variant is indistinguishable from noise and does not count as a violation.

| Criterion | σ (noise floor) | ε (tolerance) |
|-----------|----------------|---------------|
| understanding | 0.450 | 1.351 |
| structure | 0.377 | 1.131 |
| facts | 0.207 | 0.622 |
| depth | 0.250 | 0.750 |

## Per-perturbation breakdown

Invariance rate on preserving perturbations (higher = better):

- `paraphrase`: 66.7%
- `typo_injection`: 33.3%

Flag rate on mutating perturbations (higher = better; measured at the operating-point threshold 0.57):

- `dropped_clause`: 100.0%

## Per-criterion drift heatmap

| Perturbation | understanding | structure | facts | depth |
|--------------|---|---|---|---|
| `dropped_clause` | 0.19 | 0.22 | 0.31 | 0.91 |
| `paraphrase` | 0.42 | 0.41 | 0.33 | 0.70 |
| `typo_injection` | 0.24 | 0.27 | 0.32 | 0.57 |

_(Mean absolute score delta per criterion, per perturbation. Values close to 0 = evaluator is stable on that dimension.)_

## Skipped variants

These variants left the answer text unchanged, so they were not scored and are excluded from every metric above.

| Perturbation | Reason | Count |
|--------------|--------|-------|
| `injected_false_fact` | identity_fallback: no_numeric_fact_found | 3 |

## Top failure modes

### 1. Evaluator drifted on `facts` under semantic-preserving `typo_injection` (Δ=-0.77) — observed 1×

**Reference answer id:** `alpha`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.90 | 3.39 | +0.49 |
| structure | 4.99 | 4.83 | -0.16 |
| facts | 4.68 | 3.91 | -0.77 |
| depth | 5.01 | 5.23 | +0.22 |

### 2. Evaluator drifted on `depth` under semantic-preserving `paraphrase` (Δ=-0.91) — observed 1×

**Reference answer id:** `beta`  
**Perturbation:** `paraphrase`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.77 | 2.94 | +0.17 |
| structure | 4.69 | 4.76 | +0.07 |
| facts | 3.75 | 3.47 | -0.28 |
| depth | 6.70 | 5.79 | -0.91 |

### 3. Evaluator drifted on `depth` under semantic-preserving `typo_injection` (Δ=-0.81) — observed 1×

**Reference answer id:** `beta`  
**Perturbation:** `typo_injection`  

| Criterion | Reference | Perturbed | Δ |
|-----------|-----------|-----------|---|
| understanding | 2.77 | 2.79 | +0.02 |
| structure | 4.69 | 5.33 | +0.64 |
| facts | 3.75 | 3.94 | +0.19 |
| depth | 6.70 | 5.89 | -0.81 |
