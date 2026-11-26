# Ready-to-Copy Manuscript Tables (`rev3`)

Means ± population sd (`ddof = 0`), 3 decimals (2 decimals for CRPS/MIS). Car Parts uses Snyder 1,046 (`rev3`); UCI uses `rev2`; TSB-empirical mixture reports mean ± `ddof = 0` sd over 3 deterministic rolling origins.

## Table 6 — Car Parts Point Forecast Accuracy (`rev3`, Snyder 1,046)

| Model | MASE | RMSSE |
|---|---|---|
| Croston | 0.766 ± 0.029 | 0.629 ± 0.030 |
| SBA | 0.719 ± 0.031 | 0.613 ± 0.031 |
| TSB | 0.701 ± 0.042 | 0.618 ± 0.032 |
| Plain Ens. | 0.750 ± 0.025 | 0.613 ± 0.028 |
| Hurdle-only | 0.582 ± 0.066 | 0.645 ± 0.031 |
| H-LGBM-TAN (hard) | 0.582 ± 0.066 | 0.645 ± 0.031 |
| H-LGBM-TAN (soft) | 0.594 ± 0.046 | 0.623 ± 0.034 |
| H-LGBM-TAN (hybrid) | 0.594 ± 0.046 | 0.623 ± 0.034 |
| TSB-empirical mixture | 0.701 ± 0.042 | 0.618 ± 0.032 |

## Table 7 — Car Parts Probabilistic Performance (`rev3`, Snyder 1,046)

| Model | SPL | CRPS | MIS (αₘ=0.20) | Cov(all) | Cov(occ) | Cov(tail) |
|---|---|---|---|---|---|---|
| Naive Prob. | 0.241 ± 0.009 | 0.47 ± 0.03 | 3.01 ± 0.23 | 0.840 ± 0.014 | 0.708 ± 0.012 | 0.002 ± 0.003 |
| Hurdle-LGBM-QR | 0.303 ± 0.036 | 0.60 ± 0.09 | 5.80 ± 0.79 | 0.599 ± 0.053 | 0.373 ± 0.094 | 0.071 ± 0.012 |
| H-LGBM-TAN (hard) | 0.301 ± 0.036 | 0.59 ± 0.09 | 5.84 ± 0.81 | 0.587 ± 0.068 | 0.336 ± 0.078 | 0.068 ± 0.016 |
| H-LGBM-TAN (soft) | 0.286 ± 0.010 | 0.56 ± 0.03 | 5.15 ± 0.26 | 0.107 ± 0.029 | 0.348 ± 0.071 | 0.023 ± 0.019 |
| H-LGBM-TAN (hybrid) | 0.301 ± 0.036 | 0.59 ± 0.09 | 5.84 ± 0.81 | 0.587 ± 0.068 | 0.336 ± 0.078 | 0.068 ± 0.016 |
| H-LGBM-TAN (mixture) | 0.183 ± 0.013 | 0.36 ± 0.04 | 2.83 ± 0.18 | 0.935 ± 0.011 | 0.785 ± 0.027 | 0.148 ± 0.045 |
| H-LGBM-TAN + CQR | 0.287 ± 0.010 | 0.56 ± 0.03 | 5.17 ± 0.25 | 0.107 ± 0.029 | 0.346 ± 0.070 | 0.023 ± 0.019 |
| H-LGBM-TAN + ACI | 0.205 ± 0.011 | 0.40 ± 0.03 | 2.77 ± 0.24 | 0.800 ± 0.000 | 0.656 ± 0.025 | 0.064 ± 0.033 |
| H-LGBM-TAN + AgACI | 0.205 ± 0.011 | 0.40 ± 0.03 | 2.76 ± 0.24 | 0.807 ± 0.002 | 0.659 ± 0.024 | 0.065 ± 0.033 |
| H-LGBM-TAN Hybrid + CQR | 26.572 ± 8.844 | 52.49 ± 17.87 | 784.33 ± 267.79 | 0.946 ± 0.014 | 0.821 ± 0.046 | 0.520 ± 0.088 |
| H-LGBM-TAN Hybrid + ACI | 26.572 ± 8.844 | 52.49 ± 17.87 | 784.33 ± 267.79 | 0.946 ± 0.014 | 0.821 ± 0.046 | 0.520 ± 0.088 |
| H-LGBM-TAN Hybrid + Mondrian CQR | 0.213 ± 0.024 | 0.42 ± 0.06 | 3.23 ± 0.39 | 0.869 ± 0.047 | 0.780 ± 0.021 | 0.212 ± 0.065 |
| H-LGBM-TAN Soft + Mondrian CQR | 0.208 ± 0.011 | 0.41 ± 0.03 | 2.84 ± 0.23 | 0.827 ± 0.023 | 0.670 ± 0.011 | 0.028 ± 0.023 |
| TSB-empirical mixture | 0.193 ± 0.016 | 0.38 ± 0.04 | 2.93 ± 0.24 | 0.921 ± 0.008 | 0.742 ± 0.006 | 0.238 ± 0.016 |

## Table 8 — Car Parts ACI Sensitivity & AgACI (`rev3`, Snyder 1,046)

| Method / γ | Cov(all) | Cov(occ) |
|---|---|---|
| H-LGBM-TAN + ACI (g=0.001) | 0.802 ± 0.007 | 0.653 ± 0.024 |
| H-LGBM-TAN + ACI (g=0.005) | 0.799 ± 0.002 | 0.654 ± 0.025 |
| H-LGBM-TAN + ACI (g=0.01) | 0.799 ± 0.001 | 0.655 ± 0.025 |
| H-LGBM-TAN + ACI (g=0.02) | 0.800 ± 0.000 | 0.656 ± 0.025 |
| H-LGBM-TAN + ACI (g=0.05) | 0.800 ± 0.000 | 0.660 ± 0.023 |
| H-LGBM-TAN + ACI (g=0.1) | 0.797 ± 0.001 | 0.667 ± 0.023 |
| H-LGBM-TAN + AgACI | 0.807 ± 0.002 | 0.659 ± 0.024 |

## Table 5 — Car Parts Stage 2 Loss Weight λ Sweep (`rev3`)

| λ | Car Parts SPL (`rev3`) | Car Parts MSE (`rev3`) | UCI SPL (`v1`) | UCI MSE (`v1`) |
|---|---|---|---|---|
| 0.1 | 0.491 ± 0.026 | 2.289 ± 0.185 | 0.448 ± 0.048 | 45465.504 ± 11912.824 |
| 0.5 | 0.489 ± 0.024 | 2.283 ± 0.176 | 0.450 ± 0.048 | 45461.361 ± 11907.147 |
| 0.9 | 0.493 ± 0.027 | 2.312 ± 0.196 | 0.449 ± 0.050 | 45467.028 ± 11902.020 |

## Table 10 — Car Parts Mixture Without TAN Ablation (`rev3`)

| Model | SPL | CRPS | Cov(all) | Cov(occ) |
|---|---|---|---|---|
| Hurdle-LGBM-QR (hard gate) | 0.303 ± 0.036 | 0.60 ± 0.09 | 0.599 ± 0.053 | 0.373 ± 0.094 |
| Mixture on LGBM-QR | 0.184 ± 0.013 | 0.36 ± 0.04 | 0.938 ± 0.005 | 0.796 ± 0.011 |
| H-LGBM-TAN (mixture) | 0.183 ± 0.013 | 0.36 ± 0.04 | 0.935 ± 0.011 | 0.785 ± 0.027 |

## Table 11 — Cross-Dataset Conformal Calibration Instability & Gate Miss Rates

| Dataset | Hybrid + CQR SPL | Hybrid + ACI SPL | Soft + ACI SPL | val_missed_frac | test_missed_frac | Hybrid + CQR Qₙ |
|---|---|---|---|---|---|---|
| UCI (`rev2`) | 0.439 ± 0.033 | 167.16 ± 96.83 | 0.416 ± 0.036 | 0.116 ± 0.012 | 0.497 ± 0.094 | 0.067 ± 0.076 |
| Car Parts (`rev3`) | 26.57 ± 8.84 | 26.57 ± 8.84 | 0.205 ± 0.011 | 0.491 ± 0.066 | 0.583 ± 0.100 | 1133.33 ± 339.93 |
| M5 (`v1` + `F2`) | 48.39 ± 34.05 | 48.54 ± 33.84 | 0.324 ± 0.010 | 0.222 ± 0.045 | 0.215 ± 0.026 | not computed |

## Table 5b — Computational Time & Memory (UCI `rev2` & Car Parts `rev3`)

| Metric | UCI (`rev2`) | Car Parts (`rev3`) |
|---|---|---|
| Stage 1 fit (s) | 3.42 ± 0.60 | 3.06 ± 1.25 |
| Stage 1 predict (s) | 0.290 ± 0.033 | 0.099 ± 0.041 |
| LGBM-QR fit (s) | 1.14 ± 0.15 | 1.42 ± 0.62 |
| LGBM-QR predict (s) | 0.250 ± 0.038 | 0.104 ± 0.036 |
| TAN fit (s) | 14.89 ± 10.14 | 47.02 ± 10.92 |
| TAN predict val (s) | 10.12 ± 0.87 | 9.41 ± 3.37 |
| TAN predict test (s) | 26.58 ± 0.61 | 12.40 ± 5.51 |
| Calibration all (s) | 121.67 ± 2.80 | 27.60 ± 15.15 |
| Stage 1 latency (ms / 1k) | 16.11 ± 1.86 | 15.73 ± 6.57 |
| TAN latency (ms / 1k) | 1476.7 ± 34.1 | 1975.3 ± 877.9 |
| Full inference latency Stage1+TAN (ms / 1k) | 1492.8 ± 35.5 | 1991.0 ± 884.3 |
| Hurdle-only total (s) | 3.71 ± 0.61 | 3.15 ± 1.29 |
| Full-pipeline total (s) | 177.0 ± 12.0 | 99.6 ± 33.6 |
| Ratio Full / Hurdle-only (x) | 48.59 ± 5.86 | 32.27 ± 3.19 |
| CPU RSS mean ± sd / max (MB) | 449 ± 123 (max 845) | 565 ± 147 (max 1083) |
| GPU VRAM peak max (MB) | 43 | 37 |

## New Table — Upper-Tail Coverage and Shortfall (`y > 90th positive training percentile`)

| Dataset | Model | Cov(tail) | Shortfall(tail) |
|---|---|---|---|
| UCI (`rev2`) | H-LGBM-TAN (mixture) | 0.045 ± 0.029 | 366.63 ± 103.47 |
| UCI (`rev2`) | H-LGBM-TAN + ACI | 0.187 ± 0.093 | 329.90 ± 120.62 |
| UCI (`rev2`) | H-LGBM-TAN + AgACI | 0.220 ± 0.101 | 322.71 ± 121.30 |
| UCI (`rev2`) | H-LGBM-TAN (hybrid) | 0.066 ± 0.030 | 363.40 ± 102.98 |
| UCI (`rev2`) | H-LGBM-TAN Hybrid + Mondrian CQR | 0.070 ± 0.031 | 362.55 ± 102.84 |
| UCI (`rev2`) | TSB-empirical mixture (3 origins) | 0.079 ± 0.013 | 326.82 ± 103.58 |
| Car Parts (`rev3`) | H-LGBM-TAN (mixture) | 0.148 ± 0.045 | 2.25 ± 0.25 |
| Car Parts (`rev3`) | H-LGBM-TAN + ACI | 0.064 ± 0.033 | 2.86 ± 0.19 |
| Car Parts (`rev3`) | H-LGBM-TAN + AgACI | 0.065 ± 0.033 | 2.84 ± 0.19 |
| Car Parts (`rev3`) | H-LGBM-TAN (hybrid) | 0.068 ± 0.016 | 3.36 ± 0.27 |
| Car Parts (`rev3`) | H-LGBM-TAN Hybrid + Mondrian CQR | 0.212 ± 0.065 | 2.46 ± 0.25 |
| Car Parts (`rev3`) | TSB-empirical mixture (3 origins) | 0.238 ± 0.016 | 2.15 ± 0.17 |

## New Table — TSB-Empirical Mixture Baseline Across All Three Benchmarks (Deterministic, 3 Origins)

| Dataset | MASE | RMSSE | SPL | CRPS | MIS (αₘ=0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) |
|---|---|---|---|---|---|---|---|---|---|
| uci | 1.329 ± 0.175 | 0.630 ± 0.103 | 0.419 ± 0.021 | 24.48 ± 0.56 | 230.72 ± 15.78 | 0.889 ± 0.012 | 0.734 ± 0.011 | 0.079 ± 0.013 | 326.82 ± 103.58 |
| carparts | 0.701 ± 0.042 | 0.618 ± 0.032 | 0.193 ± 0.016 | 0.38 ± 0.04 | 2.93 ± 0.24 | 0.921 ± 0.008 | 0.742 ± 0.006 | 0.238 ± 0.016 | 2.15 ± 0.17 |
| m5 | 1.030 ± 0.037 | 0.793 ± 0.025 | 0.338 ± 0.010 | 0.57 ± 0.02 | 4.20 ± 0.18 | 0.911 ± 0.010 | 0.788 ± 0.002 | 0.648 ± 0.010 | 1.98 ± 0.29 |

## New Table — Two-Way (Runs × Series) and One-Way Bootstrap 95% CIs (5,000 Resamples, Seed 0)

| Dataset | Comparison | Method | Mean Diff | 95% CI | Excludes 0? |
|---|---|---|---|---|---|
| uci | MASE(Hurdle-only) - MASE(Hybrid) | two_way_5000 | +0.0334 | [+0.0212, +0.0494] | Yes |
| uci | MASE(Hurdle-only) - MASE(Hybrid) | series_only_5000 | +0.0334 | [+0.0216, +0.0478] | Yes |
| uci | MASE(Hurdle-only) - MASE(Hybrid) | runs_only_5000 | +0.0334 | [+0.0296, +0.0373] | Yes |
| uci | SPL(Mixture) - SPL(Hybrid) | two_way_5000 | -0.0098 | [-0.0129, -0.0069] | Yes |
| uci | SPL(Mixture) - SPL(Hybrid) | series_only_5000 | -0.0098 | [-0.0120, -0.0077] | Yes |
| uci | SPL(Mixture) - SPL(Hybrid) | runs_only_5000 | -0.0098 | [-0.0119, -0.0078] | Yes |
| uci | SPL(Mixture) - SPL(Soft + ACI) | two_way_5000 | +0.0146 | [+0.0058, +0.0246] | Yes |
| uci | SPL(Mixture) - SPL(Soft + ACI) | series_only_5000 | +0.0146 | [+0.0069, +0.0235] | Yes |
| uci | SPL(Mixture) - SPL(Soft + ACI) | runs_only_5000 | +0.0146 | [+0.0100, +0.0190] | Yes |
| uci | SPL(Mixture) - SPL(TSB-empirical mixture) | two_way_5000 | +0.0109 | [-0.0145, +0.0278] | No |
| uci | SPL(Mixture) - SPL(TSB-empirical mixture) | series_only_5000 | +0.0109 | [-0.0071, +0.0264] | No |
| uci | SPL(Mixture) - SPL(TSB-empirical mixture) | runs_only_5000 | +0.0109 | [-0.0004, +0.0218] | No |
| carparts | MASE(Hurdle-only) - MASE(Hybrid) | two_way_5000 | -0.0116 | [-0.0246, +0.0007] | No |
| carparts | MASE(Hurdle-only) - MASE(Hybrid) | series_only_5000 | -0.0116 | [-0.0166, -0.0067] | Yes |
| carparts | MASE(Hurdle-only) - MASE(Hybrid) | runs_only_5000 | -0.0116 | [-0.0231, -0.0001] | Yes |
| carparts | SPL(Mixture) - SPL(Hybrid) | two_way_5000 | -0.1180 | [-0.1310, -0.1041] | Yes |
| carparts | SPL(Mixture) - SPL(Hybrid) | series_only_5000 | -0.1180 | [-0.1239, -0.1125] | Yes |
| carparts | SPL(Mixture) - SPL(Hybrid) | runs_only_5000 | -0.1180 | [-0.1297, -0.1058] | Yes |
| carparts | SPL(Mixture) - SPL(Soft + ACI) | two_way_5000 | -0.0218 | [-0.0236, -0.0200] | Yes |
| carparts | SPL(Mixture) - SPL(Soft + ACI) | series_only_5000 | -0.0218 | [-0.0233, -0.0202] | Yes |
| carparts | SPL(Mixture) - SPL(Soft + ACI) | runs_only_5000 | -0.0218 | [-0.0227, -0.0209] | Yes |
| carparts | SPL(Mixture) - SPL(TSB-empirical mixture) | two_way_5000 | -0.0098 | [-0.0123, -0.0072] | Yes |
| carparts | SPL(Mixture) - SPL(TSB-empirical mixture) | series_only_5000 | -0.0098 | [-0.0117, -0.0078] | Yes |
| carparts | SPL(Mixture) - SPL(TSB-empirical mixture) | runs_only_5000 | -0.0098 | [-0.0112, -0.0083] | Yes |
