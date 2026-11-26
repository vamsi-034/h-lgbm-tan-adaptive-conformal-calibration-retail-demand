# DeepAR and TFT Benchmarks — Manuscript Tables (`rev4`)

Means ± population standard deviation (`ddof = 0`) over `15` rolling-origin runs (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`). Format uses `3` decimals everywhere (`2` decimals for `CRPS` and `MIS` on UCI).
Note on **DeepAR** (Negative Binomial output): all `15` M5 and `15` Car Parts splits have `finite_ok = True` and exact test-row alignment, yet `2–12` series per M5 split (`median = 5/500`) and `1–21` series per Car Parts split (`median = 3/1,046`) exhibit compounding autoregressive sample runaway (flagging `retried_divergence` once each on M5 `o0 s43` and Car Parts `o1 s44`, `o1 s46`; reproduced identically).

## 1. M5 Rows (Table 8 Format, 500 Series, `N = 45,000`/split)

| Model | MASE | SPL | CRPS approx. | Cov(all) | Cov(occ) |
|---|---|---|---|---|---|
| DeepAR (NegBin) | 377,567.555 ± 670,434.447 | 161,593.471 ± 266,573.359 | 265,992.005 ± 434,066.036 | 0.919 ± 0.008 | 0.797 ± 0.014 |
| TFT | 1.051 ± 0.043 | 0.349 ± 0.014 | 0.584 ± 0.030 | 0.811 ± 0.082 | 0.700 ± 0.026 |

*Reference M5 comparators (`v1_submission` / `rev3`, 3 decimals):*
- Hurdle-only: `MASE = 0.954 ± 0.028`
- H-LGBM-TAN (mixture): `MASE = 0.944 ± 0.036`, `SPL = 0.299 ± 0.010`, `CRPS = 0.500 ± 0.026`, `Cov(all) = 0.917 ± 0.007`, `Cov(occ) = 0.782 ± 0.017`
- H-LGBM-TAN + ACI: `MASE = 0.944 ± 0.036`, `SPL = 0.324 ± 0.010`, `CRPS = 0.542 ± 0.026`, `Cov(all) = 0.800 ± 0.000`, `Cov(occ) = 0.715 ± 0.012`
- TSB-empirical mixture (`3` origins): `MASE = 1.030 ± 0.037`, `SPL = 0.338 ± 0.010`, `CRPS = 0.566 ± 0.025`, `Cov(all) = 0.911 ± 0.010`, `Cov(occ) = 0.788 ± 0.002`

## 2. Car Parts Point & Probabilistic Rows (Tables 6 & 7 Format, Snyder 1,046, `N = 6,276`/split)

### Table 6 Format — Point Accuracy

| Model | MASE | RMSSE |
|---|---|---|
| DeepAR (NegBin) | 2,243,612.332 ± 3,322,849.376 | 20,900,349.322 ± 20,850,227.454 |
| TFT | 0.519 ± 0.056 | 0.670 ± 0.038 |
| Hurdle-only (`rev3`) | 0.582 ± 0.066 | 0.645 ± 0.031 |
| H-LGBM-TAN (hybrid/soft, `rev3`) | 0.594 ± 0.046 | 0.623 ± 0.034 |
| TSB-empirical mixture (`rev3`) | 0.701 ± 0.042 | 0.618 ± 0.032 |

### Table 7 Format — Probabilistic Performance (`MIS` at αₘ = 0.20)

| Model | SPL | CRPS | Cov(all) | Cov(occ) | Cov(tail) | MIS (αₘ=0.20) |
|---|---|---|---|---|---|---|
| DeepAR (NegBin) | 907,659.769 ± 1,352,577.199 | 1,770,822.820 ± 2,649,583.303 | 0.928 ± 0.014 | 0.777 ± 0.023 | 0.026 ± 0.014 | 15,620,202.693 ± 23,470,694.627 |
| TFT | 0.189 ± 0.016 | 0.372 ± 0.041 | 0.749 ± 0.099 | 0.558 ± 0.072 | 0.136 ± 0.059 | 3.018 ± 0.271 |
| H-LGBM-TAN (mixture, `rev3`) | 0.183 ± 0.013 | 0.361 ± 0.035 | 0.935 ± 0.011 | 0.785 ± 0.027 | 0.148 ± 0.045 | 2.831 ± 0.181 |
| H-LGBM-TAN + ACI (`rev3`) | 0.205 ± 0.011 | 0.404 ± 0.033 | 0.800 ± 0.000 | 0.656 ± 0.025 | 0.064 ± 0.033 | 2.765 ± 0.244 |
| TSB-empirical mixture (`rev3`) | 0.193 ± 0.016 | 0.381 ± 0.041 | 0.921 ± 0.008 | 0.742 ± 0.006 | 0.238 ± 0.016 | 2.934 ± 0.242 |

## 3. Upper-Tail Coverage & Shortfall (`y > 90th positive training percentile`)

| Dataset | Model | Cov(tail) | Shortfall(tail) | Mean n_tail |
|---|---|---|---|---:|
| M5 | DeepAR (NegBin) | 0.540 ± 0.044 | 3.331 ± 0.358 | 1164.0 |
| M5 | TFT | 0.527 ± 0.066 | 2.932 ± 0.291 | 1164.0 |
| Car Parts (`rev3`) | DeepAR (NegBin) | 0.026 ± 0.014 | 3.048 ± 0.184 | 122.7 |
| Car Parts (`rev3`) | TFT | 0.136 ± 0.059 | 2.507 ± 0.099 | 122.7 |
| UCI (`rev2` split def.) | DeepAR (NegBin) | 0.043 ± 0.021 | 362.04 ± 102.73 | 926.7 |
| UCI (`rev2` split def.) | TFT | 0.039 ± 0.012 | 363.14 ± 103.86 | 926.7 |

## 4. Runtime Summary (Mean ± `ddof = 0` SD per Run, Seconds on GPU)

| Model | Dataset | train_time (s) | infer_time (s) |
|---|---|---:|---:|
| DeepAR (NegBin) | M5 | 104.753 ± 2.499 | 6.278 ± 0.091 |
| TFT | M5 | 107.994 ± 2.660 | 1.188 ± 0.084 |
| DeepAR (NegBin) | Car Parts | 67.713 ± 0.433 | 2.481 ± 0.035 |
| TFT | Car Parts | 84.349 ± 3.049 | 1.391 ± 0.140 |
| DeepAR (NegBin) | UCI | 163.466 ± 68.298 | 4.449 ± 2.113 |
| TFT | UCI | 102.547 ± 4.821 | 0.359 ± 0.020 |

## 5. Step 4 — UCI MIS (`αₘ = 0.20`) for Table 3 & Parity Check (`rev4` vs. Existing `results/*_uci_results.csv`)

| Model | Metric Source | MASE | SPL | CRPS | MIS (αₘ=0.20) | MIS_a010 (αₘ=0.10) | Cov(all) | Cov(occ) |
|---|---|---|---|---|---|---|---|---|
| DeepAR (NegBin) | `rev4` (GPU) | 0.958 ± 0.081 | 0.426 ± 0.040 | 24.80 ± 1.49 | **232.32 ± 14.25** | 435.53 ± 30.55 | 0.810 ± 0.042 | 0.539 ± 0.072 |
| DeepAR (NegBin) | Existing `results/deepar_uci_results.csv` | 0.959 ± 0.082 | 0.431 ± 0.041 | 25.13 ± 1.42 | — | 438.46 ± 24.64 | 0.829 ± 0.026 | 0.582 ± 0.039 |
| TFT | `rev4` (GPU) | 0.965 ± 0.082 | 0.430 ± 0.041 | 25.03 ± 1.38 | **234.76 ± 13.22** | 440.74 ± 28.81 | 0.623 ± 0.125 | 0.546 ± 0.039 |
| TFT | Existing `results/tft_uci_results.csv` (CPU) | 0.974 ± 0.077 | 0.418 ± 0.038 | 24.35 ± 1.40 | — | 446.26 ± 27.80 | 0.630 ± 0.135 | 0.537 ± 0.054 |

*Reference UCI (`rev2` / `rev3`):* H-LGBM-TAN (mixture) `SPL = 0.430 ± 0.031`, `MIS = 239.65 ± 5.53`; H-LGBM-TAN + ACI `SPL = 0.416 ± 0.036`, `MIS = 226.77 ± 8.50`; Hurdle-only `MASE = 0.977 ± 0.068`.
