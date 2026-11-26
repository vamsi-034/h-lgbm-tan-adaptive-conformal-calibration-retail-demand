# Revision 2 — Key Factual Findings Summary

*Note: Evaluated on **UCI Online Retail II** and **Car Parts** (15 runs each). M5 was skipped by author instruction, so M5 rev2/new metrics are not included.*

## 1. Mondrian CQR Stability and Coverage vs. Hybrid + CQR and Mixture

| Dataset | Model | SPL | Cov(all) | Cov(occ) |
|---|---|---:|---:|---:|
| uci | H-LGBM-TAN Hybrid + CQR | 0.439 ± 0.033 | 0.712 ± 0.083 | 0.445 ± 0.092 |
| uci | H-LGBM-TAN Hybrid + Mondrian CQR | 0.438 ± 0.033 | 0.731 ± 0.043 | 0.443 ± 0.085 |
| uci | H-LGBM-TAN Soft + Mondrian CQR | 0.426 ± 0.033 | 0.695 ± 0.037 | 0.453 ± 0.081 |
| uci | H-LGBM-TAN (mixture) | 0.430 ± 0.031 | 0.774 ± 0.052 | 0.452 ± 0.092 |
| carparts | H-LGBM-TAN Hybrid + CQR | 440.772 ± 350.304 | 0.910 ± 0.176 | 0.806 ± 0.036 |
| carparts | H-LGBM-TAN Hybrid + Mondrian CQR | 0.356 ± 0.067 | 0.782 ± 0.093 | 0.404 ± 0.201 |
| carparts | H-LGBM-TAN Soft + Mondrian CQR | 0.285 ± 0.009 | 0.739 ± 0.131 | 0.393 ± 0.022 |
| carparts | H-LGBM-TAN (mixture) | 0.245 ± 0.006 | 0.906 ± 0.004 | 0.576 ± 0.019 |

## 2. Gate Miss Rates (Validation vs. Test) and Hybrid + CQR Calibration Factor (Qn)

| Dataset | val_missed_frac | test_missed_frac | Hybrid + CQR Qn |
|---|---:|---:|---:|
| uci | 0.116 ± 0.012 | 0.497 ± 0.094 | 0.067 ± 0.076 |
| carparts | 0.616 ± 0.267 | 0.644 ± 0.267 | 10733.355 ± 5091.995 |

## 3. Upper-Tail Coverage and Shortfall (y_true > 90th positive training quantile)

| Dataset | Model | Cov(tail) | Shortfall(tail) |
|---|---|---:|---:|
| uci | H-LGBM-TAN (mixture) | 0.045 ± 0.029 | 366.626 ± 103.475 |
| uci | H-LGBM-TAN + ACI | 0.187 ± 0.093 | 329.904 ± 120.621 |
| uci | H-LGBM-TAN (hybrid) | 0.066 ± 0.030 | 363.398 ± 102.983 |
| carparts | H-LGBM-TAN (mixture) | 0.000 ± 0.000 | 23.093 ± 0.635 |
| carparts | H-LGBM-TAN + ACI | 0.002 ± 0.003 | 26.717 ± 0.545 |
| carparts | H-LGBM-TAN (hybrid) | 0.029 ± 0.042 | 23.672 ± 6.471 |

## 4. Clustered Series-Level Bootstrap vs. i.i.d. Run-Level Bootstrap (95% CI)

| Dataset | Comparison | Method | Mean Diff | 95% CI |
|---|---|---|---:|---:|
| uci | MASE(Hurdle-only) - MASE(Hybrid) | cluster_series_5000 | +0.0334 | [+0.0216, +0.0478] |
| uci | MASE(Hurdle-only) - MASE(Hybrid) | iid_15runs_5000 | +0.0334 | [+0.0296, +0.0373] |
| uci | SPL(Mixture) - SPL(Hybrid) | cluster_series_5000 | -0.0098 | [-0.0120, -0.0077] |
| uci | SPL(Mixture) - SPL(Hybrid) | iid_15runs_5000 | -0.0098 | [-0.0119, -0.0078] |
| uci | SPL(Mixture) - SPL(Soft + ACI) | cluster_series_5000 | +0.0146 | [+0.0069, +0.0235] |
| uci | SPL(Mixture) - SPL(Soft + ACI) | iid_15runs_5000 | +0.0146 | [+0.0100, +0.0188] |
| carparts | MASE(Hurdle-only) - MASE(Hybrid) | cluster_series_5000 | +0.0572 | [+0.0545, +0.0600] |
| carparts | MASE(Hurdle-only) - MASE(Hybrid) | iid_15runs_5000 | +0.0572 | [+0.0116, +0.1048] |
| carparts | SPL(Mixture) - SPL(Hybrid) | cluster_series_5000 | -0.1443 | [-0.1473, -0.1412] |
| carparts | SPL(Mixture) - SPL(Hybrid) | iid_15runs_5000 | -0.1443 | [-0.1876, -0.1035] |
| carparts | SPL(Mixture) - SPL(Soft + ACI) | cluster_series_5000 | -0.0399 | [-0.0409, -0.0388] |
| carparts | SPL(Mixture) - SPL(Soft + ACI) | iid_15runs_5000 | -0.0399 | [-0.0412, -0.0385] |

## 5. Changes Exceeding Threshold vs. v1_submission (>0.005 or >1% for CRPS/MIS)

| Dataset | Model | Metric | Old (v1) | New (rev2) | Abs Diff | Rel (%) |
|---|---|---|---:|---:|---:|---:|
| uci | Plain Ens. | SPEC | 199.0613 | 199.0433 | 0.0180 | 0.01% |
| uci | Hurdle-only | SPEC | 223.4444 | 223.4564 | 0.0120 | 0.01% |
| uci | Hurdle-LGBM-QR | SPEC | 219.5343 | 219.7468 | 0.2125 | 0.10% |
| uci | H-LGBM-TAN (hard) | SPEC | 223.4444 | 223.4564 | 0.0120 | 0.01% |
| uci | H-LGBM-TAN (soft) | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN (hybrid) | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN + CQR | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN + ACI | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN + AgACI | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN Hybrid + CQR | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN Hybrid + CQR | Cov(all) | 0.6988 | 0.7121 | 0.0133 | 1.90% |
| uci | H-LGBM-TAN Hybrid + CQR | Qn | 0.0606 | 0.0669 | 0.0063 | 10.32% |
| uci | H-LGBM-TAN Hybrid + ACI | SPL | 171.4427 | 167.1603 | 4.2823 | 2.50% |
| uci | H-LGBM-TAN Hybrid + ACI | CRPS | 10302.3147 | 10071.2171 | 231.0976 | 2.24% |
| uci | H-LGBM-TAN Hybrid + ACI | MIS | 154568.0013 | 151102.4609 | 3465.5404 | 2.24% |
| uci | H-LGBM-TAN Hybrid + ACI | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
| uci | H-LGBM-TAN (mixture) | SPEC | 229.8615 | 229.8369 | 0.0246 | 0.01% |
