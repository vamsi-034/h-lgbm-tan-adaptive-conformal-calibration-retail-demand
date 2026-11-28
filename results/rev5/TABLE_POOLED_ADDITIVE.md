# Pooled Additive Conformal Controls (`rev5`, Reviewer 1 Comment 4)

Means ± population standard deviation (`ddof = 0`) over `15` rolling-origin runs (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`).
Both new controls reuse `mondrian_cqr` / `apply_mondrian` with a single pooled group `g = 0` (`max(q10 - y, y - q90)`), evaluated on all validation days (`all days`) and positive-demand validation days (`positive days`).
Format: `3` decimals for `SPL`, `MIS`, coverage, and `Shortfall(tail)`; `4` decimals for `Qn`.

## UCI Online Retail (`uci_online_retail_processed.csv`, N = 18,000/split)

| Model | SPL | MIS (αₘ = 0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) | Qn |
|---|---|---|---|---|---|---|---|
| Hybrid + CQR | 0.439 ± 0.033 | 244.191 ± 5.651 | 0.712 ± 0.083 | 0.445 ± 0.092 | 0.077 ± 0.035 | 361.253 ± 101.696 | 0.0669 ± 0.0760 |
| Hybrid + Mondrian CQR | 0.438 ± 0.033 | 243.857 ± 5.883 | 0.731 ± 0.043 | 0.443 ± 0.085 | 0.070 ± 0.031 | 362.547 ± 102.841 | g=0: 0.0000 ± 0.0000; g=1: 2.5027 ± 0.4286 |
| Hybrid + Pooled additive CQR (all days) | 0.436 ± 0.034 | 242.272 ± 6.280 | 0.697 ± 0.021 | 0.470 ± 0.075 | 0.068 ± 0.030 | 362.032 ± 103.001 | 1.4609 ± 0.2070 |
| Hybrid + Pooled additive CQR (positive days) | 0.437 ± 0.033 | 242.434 ± 5.543 | 0.694 ± 0.041 | 0.475 ± 0.080 | 0.068 ± 0.031 | 362.072 ± 103.079 | 1.4283 ± 0.5725 |
| Soft + CQR | 0.428 ± 0.034 | 237.441 ± 8.347 | 0.177 ± 0.028 | 0.421 ± 0.068 | 0.016 ± 0.019 | 373.687 ± 104.868 | -0.0000 ± 0.0054† |
| Soft + Mondrian CQR | 0.426 ± 0.033 | 235.814 ± 8.114 | 0.695 ± 0.037 | 0.453 ± 0.081 | 0.017 ± 0.020 | 372.859 ± 104.732 | g=0: 0.1365 ± 0.0204; g=1: 1.8587 ± 0.6863 |
| Soft + Pooled additive CQR (all days) | 0.425 ± 0.033 | 235.595 ± 8.340 | 0.700 ± 0.023 | 0.459 ± 0.074 | 0.017 ± 0.020 | 372.900 ± 104.741 | 0.7858 ± 0.1015 |
| Soft + Pooled additive CQR (positive days) | 0.419 ± 0.035 | 229.510 ± 7.944 | 0.804 ± 0.032 | 0.550 ± 0.049 | 0.019 ± 0.021 | 368.056 ± 107.253 | 5.7357 ± 3.4344 |

## Car Parts (`carparts_snyder1046.csv`, N = 6,276/split)

| Model | SPL | MIS (αₘ = 0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) | Qn |
|---|---|---|---|---|---|---|---|
| Hybrid + CQR | 26.572 ± 8.844 | 784.326 ± 267.792 | 0.946 ± 0.014 | 0.821 ± 0.046 | 0.520 ± 0.088 | 1.964 ± 0.343 | 1133.3333 ± 339.9346 |
| Hybrid + Mondrian CQR | 0.213 ± 0.024 | 3.231 ± 0.386 | 0.869 ± 0.047 | 0.780 ± 0.021 | 0.212 ± 0.065 | 2.463 ± 0.255 | g=0: 1.0000 ± 0.0000; g=1: 0.9907 ± 0.0070 |
| Hybrid + Pooled additive CQR (all days) | 0.213 ± 0.024 | 3.234 ± 0.384 | 0.857 ± 0.061 | 0.631 ± 0.223 | 0.215 ± 0.067 | 2.462 ± 0.255 | 0.9978 ± 0.0039 |
| Hybrid + Pooled additive CQR (positive days) | 0.218 ± 0.022 | 3.369 ± 0.352 | 0.915 ± 0.064 | 0.826 ± 0.058 | 0.305 ± 0.094 | 2.142 ± 0.312 | 1.4710 ± 0.4588 |
| Soft + CQR | 0.287 ± 0.010 | 5.171 ± 0.249 | 0.107 ± 0.029 | 0.346 ± 0.070 | 0.023 ± 0.019 | 3.484 ± 0.228 | -0.0039 ± 0.0037† |
| Soft + Mondrian CQR | 0.208 ± 0.011 | 2.843 ± 0.232 | 0.827 ± 0.023 | 0.670 ± 0.011 | 0.028 ± 0.023 | 3.027 ± 0.213 | g=0: 0.3716 ± 0.0079; g=1: 0.5515 ± 0.0139 |
| Soft + Pooled additive CQR (all days) | 0.208 ± 0.011 | 2.857 ± 0.222 | 0.836 ± 0.018 | 0.664 ± 0.010 | 0.027 ± 0.021 | 3.002 ± 0.214 | 0.4906 ± 0.0168 |
| Soft + Pooled additive CQR (positive days) | 0.208 ± 0.009 | 2.854 ± 0.161 | 0.925 ± 0.013 | 0.777 ± 0.023 | 0.042 ± 0.027 | 2.514 ± 0.238 | 0.9962 ± 0.0559 |

*Notes:*
- `+ CQR` rows (`Hybrid + CQR`, `Soft + CQR`) use the **normalized** conformity score `max(q10 - y, y - q90) / max(q90 - q10, min_width)` on positive-demand validation days; `Soft + CQR` (†) does not populate `Qn` in `{dataset}_results.csv`, so its `Qn` (`Qn_soft`) is aggregated from the `15` `results/rev5/run_meta/{dataset}_o*_s*.json` files (`ddof = 0`). On Car Parts `Hybrid + CQR`, division by `min_width = 1e-3` on zero-width gate-off points yields `Qn = 1133.3333 ± 339.9346` (`1000` on 13 runs, `2000` on 2 runs), driving the `88.2x` `SPL` explosion.
- `Mondrian CQR` rows calibrate two gate-stratified additive shifts (`g = 0` gate off, `g = 1` gate on) over all validation days.
- `Pooled additive CQR` rows calibrate a single group-agnostic additive shift `Qn` via `mondrian_cqr` / `apply_mondrian` with `g = 0` for all rows (`all days` uses all validation rows; `positive days` uses `cal_occ_mask`). Switching to the additive score on `positive days` alone eliminates the Car Parts `Hybrid + CQR` explosion (`SPL: 26.572 -> 0.218`). Comparing `Mondrian CQR` vs `Pooled additive CQR (all days)` isolates gate stratification (`Cov(occ): 0.780 ± 0.021 vs 0.631 ± 0.223` on Car Parts Hybrid).
