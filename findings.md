# Findings (generated from tables/; every number below is computed, none typed by hand)

Effects are differences in the AUC of F1 over k = 0..15 reviews, in F1 points (x100), A - B, with 95% BCa intervals from a family-stratified bootstrap (10000 resamples) and Holm-adjusted sign-flip permutation tests (20000 flips) over the primary contrasts. 'equivalent' = 90% CI inside +-1 F1 (TOST).

## Regime analysis: main (n = 120 RNAs)

### EVOI queries
- **EVOI vs max-entropy queries** - η=0: +0.75 [+0.01, +1.50] inconclusive; η=0.1: +0.59 [+0.13, +1.07] equivalent (|diff| < 0.01); η=0.2: +0.34 [-0.06, +0.78] equivalent (|diff| < 0.01); η=0.3: +0.37 [-0.04, +0.92] equivalent (|diff| < 0.01)
- **EVOI vs random queries** - η=0: +2.27 [+0.88, +3.43] exploratory: A better (BH q<0.05); η=0.1: +2.55 [+1.53, +3.54] exploratory: A better (BH q<0.05); η=0.2: +2.04 [+1.11, +2.93] exploratory: A better (BH q<0.05); η=0.3: +1.43 [+0.74, +2.11] exploratory: A better (BH q<0.05)

### Query selection
- **max-entropy vs random queries** - η=0: +1.52 [+0.05, +2.72] exploratory: A better (BH q<0.05); η=0.1: +1.96 [+0.96, +2.95] exploratory: A better (BH q<0.05); η=0.2: +1.70 [+0.88, +2.47] exploratory: A better (BH q<0.05); η=0.3: +1.06 [+0.37, +1.71] exploratory: A better (BH q<0.05)

### Soft Bayesian updating
- **soft vs hard constraints (entropy queries)** - η=0: -0.45 [-0.85, -0.11] equivalent (|diff| < 0.01); η=0.1: +1.49 [+0.72, +2.48] A better; η=0.2: +2.72 [+1.83, +3.80] A better; η=0.3: +3.10 [+2.01, +4.35] A better
- **soft vs hard constraints (random queries)** - η=0: -0.89 [-1.44, -0.35] exploratory: B better (BH q<0.05); η=0.1: +1.45 [+0.39, +2.64] exploratory: A better (BH q<0.05); η=0.2: +4.57 [+2.99, +6.33] exploratory: A better (BH q<0.05); η=0.3: +7.97 [+5.89, +10.22] exploratory: A better (BH q<0.05)
- **soft vs hard constraints (EVOI queries; re-fold subset)** - η=0: +0.03 [-1.56, +0.78] exploratory: inconclusive; η=0.1: +2.18 [+0.46, +5.18] exploratory: inconclusive; η=0.2: +4.71 [+2.15, +8.55] exploratory: A better (BH q<0.05); η=0.3: +6.92 [+3.54, +11.68] exploratory: A better (BH q<0.05)

### Reliability learning
- **learned vs known error rate** - η=0: -3.30 [-4.35, -2.54] B better; η=0.1: -1.66 [-2.23, -1.16] B better; η=0.2: -0.87 [-1.32, -0.52] B better; η=0.3: +0.00 [-0.54, +0.49] equivalent (|diff| < 0.01)
- **learned vs over-trusting fixed rate 0.02** - η=0.1: -1.29 [-2.07, -0.54] B better; η=0.2: +0.43 [-0.34, +1.21] inconclusive; η=0.3: +2.37 [+1.59, +3.21] A better
- **learned vs fixed default rate 0.1** - η=0.2: -0.94 [-1.57, -0.37] B better; η=0.3: +0.51 [-0.19, +1.23] inconclusive
- **learned vs over-pessimistic fixed rate 0.3** - η=0.1: +1.21 [+0.81, +1.68] exploratory: A better (BH q<0.05); η=0.2: +0.38 [-0.13, +0.86] equivalent (|diff| < 0.01)
- **learned vs hard constraints** - η=0: -3.75 [-4.98, -2.83] exploratory: B better (BH q<0.05); η=0.1: -0.17 [-1.14, +0.96] equivalent (|diff| < 0.01); η=0.2: +1.85 [+0.97, +2.84] exploratory: A better (BH q<0.05); η=0.3: +3.10 [+2.18, +4.12] exploratory: A better (BH q<0.05)

## Regime analysis: transfer (n = 120 RNAs)

### EVOI queries
- **EVOI vs max-entropy queries** - η=0: +1.57 [+0.85, +2.41] A better; η=0.1: +1.24 [+0.46, +2.10] A better; η=0.2: +0.96 [+0.31, +1.73] inconclusive; η=0.3: +0.21 [-0.32, +0.76] equivalent (|diff| < 0.01)
- **EVOI vs random queries** - η=0: +3.92 [+2.91, +4.86] exploratory: A better (BH q<0.05); η=0.1: +3.03 [+1.80, +4.15] exploratory: A better (BH q<0.05); η=0.2: +1.70 [+0.39, +2.69] exploratory: A better (BH q<0.05); η=0.3: +1.53 [+0.66, +2.42] exploratory: A better (BH q<0.05)

### Query selection
- **max-entropy vs random queries** - η=0: +2.35 [+1.07, +3.38] exploratory: A better (BH q<0.05); η=0.1: +1.79 [+0.47, +2.92] exploratory: A better (BH q<0.05); η=0.2: +0.75 [-0.41, +1.69] exploratory: inconclusive; η=0.3: +1.32 [+0.59, +2.06] exploratory: A better (BH q<0.05)

### Soft Bayesian updating
- **soft vs hard constraints (entropy queries)** - η=0: -0.14 [-0.77, +0.41] equivalent (|diff| < 0.01); η=0.1: +0.59 [-0.20, +1.44] inconclusive; η=0.2: +0.70 [-0.28, +1.75] inconclusive; η=0.3: +1.62 [+0.52, +2.70] A better
- **soft vs hard constraints (random queries)** - η=0: -1.08 [-1.74, -0.57] exploratory: B better (BH q<0.05); η=0.1: +0.49 [-0.58, +1.46] exploratory: inconclusive; η=0.2: +2.15 [+0.71, +3.52] exploratory: A better (BH q<0.05); η=0.3: +4.17 [+2.14, +6.10] exploratory: A better (BH q<0.05)

### Reliability learning
- **learned vs known error rate** - η=0: -3.75 [-4.72, -2.97] B better; η=0.1: -1.91 [-2.78, -1.26] B better; η=0.2: -0.31 [-0.72, +0.12] equivalent (|diff| < 0.01); η=0.3: +0.13 [-0.35, +0.73] equivalent (|diff| < 0.01)
- **learned vs hard constraints** - η=0: -3.90 [-5.10, -2.94] exploratory: B better (BH q<0.05); η=0.1: -1.32 [-2.29, -0.31] exploratory: B better (BH q<0.05); η=0.2: +0.39 [-0.64, +1.46] exploratory: inconclusive; η=0.3: +1.75 [+0.78, +2.70] exploratory: A better (BH q<0.05)

## Regime analysis: transfer_strict (n = 105 RNAs)

### EVOI queries
- **EVOI vs max-entropy queries** - η=0: +1.80 [+1.08, +2.81] A better; η=0.1: +1.36 [+0.46, +2.39] A better; η=0.2: +1.23 [+0.50, +2.09] A better; η=0.3: +0.05 [-0.59, +0.67] equivalent (|diff| < 0.01)
- **EVOI vs random queries** - η=0: +3.94 [+2.92, +4.90] exploratory: A better (BH q<0.05); η=0.1: +2.97 [+1.66, +4.16] exploratory: A better (BH q<0.05); η=0.2: +2.00 [+0.66, +3.04] exploratory: A better (BH q<0.05); η=0.3: +1.57 [+0.48, +2.63] exploratory: A better (BH q<0.05)

### Query selection
- **max-entropy vs random queries** - η=0: +2.14 [+0.61, +3.30] exploratory: A better (BH q<0.05); η=0.1: +1.61 [+0.16, +2.81] exploratory: A better (BH q<0.05); η=0.2: +0.77 [-0.60, +1.87] exploratory: inconclusive; η=0.3: +1.52 [+0.74, +2.35] exploratory: A better (BH q<0.05)

### Soft Bayesian updating
- **soft vs hard constraints (entropy queries)** - η=0: -0.11 [-0.72, +0.54] equivalent (|diff| < 0.01); η=0.1: +0.64 [-0.27, +1.65] inconclusive; η=0.2: +0.66 [-0.49, +1.88] inconclusive; η=0.3: +1.46 [+0.24, +2.83] inconclusive
- **soft vs hard constraints (random queries)** - η=0: -1.03 [-1.72, -0.47] exploratory: B better (BH q<0.05); η=0.1: +0.47 [-0.78, +1.54] exploratory: inconclusive; η=0.2: +2.21 [+0.76, +3.68] exploratory: A better (BH q<0.05); η=0.3: +3.80 [+1.65, +5.88] exploratory: A better (BH q<0.05)

### Reliability learning
- **learned vs known error rate** - η=0: -3.54 [-4.47, -2.80] B better; η=0.1: -1.74 [-2.61, -1.06] B better; η=0.2: -0.32 [-0.77, +0.21] equivalent (|diff| < 0.01); η=0.3: +0.15 [-0.40, +0.76] equivalent (|diff| < 0.01)
- **learned vs hard constraints** - η=0: -3.65 [-4.82, -2.62] exploratory: B better (BH q<0.05); η=0.1: -1.10 [-2.19, +0.03] exploratory: inconclusive; η=0.2: +0.34 [-0.73, +1.56] exploratory: inconclusive; η=0.3: +1.62 [+0.61, +2.74] exploratory: A better (BH q<0.05)

## Replication of main-set effects

- transfer: 9/12 primary effects replicate (same sign and CI excluding 0, or both equivalent); 22/28 of all contrasts.
- transfer_strict: 9/12 primary effects replicate (same sign and CI excluding 0, or both equivalent); 21/28 of all contrasts.

## Why is the error rate over-estimated for a reliable expert? (bias of the posterior-mean error rate, k = 8)

- truth=calibrated, probe_entropy | ens_learn | prior=loguniform_fine: bias +0.061 [+0.057, +0.064], gap closed 35%
- truth=calibrated, entropy | ens_learn | prior=loguniform_fine: bias +0.075 [+0.071, +0.080], gap closed 19%
- truth=calibrated, entropy | ens_learn | prior=uniform_fine: bias +0.136 [+0.127, +0.144], gap closed 29%
- truth=calibrated, probe_entropy | ens_learn | prior=uniform: bias +0.154 [+0.148, +0.160], gap closed 32%
- truth=calibrated, entropy | ens_learn_nr | prior=uniform: bias +0.161 [+0.153, +0.167], gap closed 29%
- truth=calibrated, entropy | ens_learn | prior=uniform: bias +0.169 [+0.161, +0.176], gap closed 26%
- truth=reference, entropy | ens_learn | prior=optimistic: bias +0.076 [+0.073, +0.079], gap closed -6%
- truth=reference, probe_entropy | ens_learn | prior=loguniform_fine: bias +0.099 [+0.088, +0.110], gap closed -5%
- truth=reference, entropy | ens_learn | prior=loguniform_fine: bias +0.101 [+0.094, +0.109], gap closed -8%
- truth=reference, entropy | ens_learn | prior=beta: bias +0.174 [+0.169, +0.180], gap closed 5%
- truth=reference, entropy | ens_learn | prior=uniform_fine: bias +0.178 [+0.168, +0.187], gap closed 7%
- truth=reference, probe_entropy | ens_learn | prior=uniform: bias +0.190 [+0.180, +0.200], gap closed 16%
- truth=reference, entropy | ens_learn_nr | prior=uniform: bias +0.193 [+0.186, +0.201], gap closed 15%
- truth=reference, entropy | ens_learn | prior=uniform: bias +0.204 [+0.196, +0.213], gap closed 10%
- truth=reference, entropy | ens_learn | prior=pessimistic: bias +0.361 [+0.356, +0.365], gap closed 8%

## Information per review about the expert's reliability (median Fisher information at eta=0.1)

- committee, reviews 1-2: median 0.480, mean 1.008; mean |p-0.5| = 0.180
- committee, reviews 3-8: median 1.196, mean 2.056; mean |p-0.5| = 0.245
- entropy, reviews 1-2: median 0.016, mean 0.298; mean |p-0.5| = 0.075
- entropy, reviews 3-8: median 0.285, mean 1.430; mean |p-0.5| = 0.174
- evoi, reviews 1-2: median 0.115, mean 0.526; mean |p-0.5| = 0.112
- evoi, reviews 3-8: median 0.510, mean 1.726; mean |p-0.5| = 0.203
- probe_entropy, reviews 1-2: median 11.111, mean 10.952; mean |p-0.5| = 0.499
- probe_entropy, reviews 3-8: median 0.094, mean 0.908; mean |p-0.5| = 0.131
- random_pred, reviews 1-2: median 5.190, mean 5.442; mean |p-0.5| = 0.341
- random_pred, reviews 3-8: median 5.641, mean 5.631; mean |p-0.5| = 0.351
