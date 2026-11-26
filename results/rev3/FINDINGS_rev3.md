# Revision 3 — Key Findings Summary

## 1. Car Parts (Snyder 1,046 Subset from Zenodo 4656022): Do Conclusions Hold?

- **Hybrid + CQR instability persists:** Uncalibrated `H-LGBM-TAN (hybrid)` achieves SPL `0.301 ± 0.036`, whereas `Hybrid + CQR` reaches `26.57 ± 8.84` (**88.2×** uncalibrated) and `Hybrid + ACI` reaches `26.57 ± 8.84` (`Qn = 1133.33`, `val_missed = 0.491`, `test_missed = 0.583`).
- **Mixture leads Car Parts SPL:** `H-LGBM-TAN (mixture)` achieves the lowest Car Parts SPL at `0.183 ± 0.013` (`CRPS = 0.361`, `Cov(all) = 0.935`, `Cov(occ) = 0.785`, `Cov(tail) = 0.148`), ahead of `H-LGBM-TAN + AgACI` (`0.205`), `H-LGBM-TAN + ACI` (`0.205`, `Cov(occ) = 0.656`), and `TSB-empirical mixture` (`0.193`).
- **Mondrian CQR is stable:** Both `Hybrid + Mondrian CQR` (`SPL = 0.213`, `Cov(all) = 0.869`, `Cov(occ) = 0.780`) and `Soft + Mondrian CQR` (`SPL = 0.208`, `Cov(all) = 0.827`, `Cov(occ) = 0.670`) avoid explosion.
- **Nuance on point accuracy (MASE vs. RMSSE):** Unlike legacy Car Parts, `H-LGBM-TAN (hard)` / `Hurdle-only` have slightly lower mean MASE (`0.582 ± 0.066`) than `(soft)` / `(hybrid)` (`0.594 ± 0.046`), though `(soft)` / `(hybrid)` have lower run-to-run variance and lower RMSSE (`0.623` vs. `0.645`, with `Plain Ens.` at `0.613`), and the two-way bootstrap MASE CI crosses zero (see Section 4).

## 2. M5 Stage 1 Gate Miss Rate (F2, 500 Series × 15 Runs)

- `theta = 0.353 ± 0.029`, `val_missed_frac = 0.222 ± 0.045`, `test_missed_frac = 0.215 ± 0.026` (test recall `0.785 ± 0.026`, ROC AUC `0.826 ± 0.020`, PR AUC `0.744 ± 0.011`).

## 3. TSB-Empirical Mixture vs. H-LGBM-TAN Mixture vs. Mixture on LGBM-QR (F5)

- **UCI:** TSB-empirical mixture SPL `0.419 ± 0.021` vs. H-LGBM-TAN (mixture) `0.430 ± 0.031` vs. Mixture on LGBM-QR `0.418 ± 0.027`.
- **Car Parts (`rev3`):** TSB-empirical mixture SPL `0.193 ± 0.016` vs. H-LGBM-TAN (mixture) `0.183 ± 0.013` vs. Mixture on LGBM-QR `0.184 ± 0.013`.
- **M5 (500 series):** TSB-empirical mixture SPL `0.338 ± 0.010` (`MASE = 1.030`, `Cov(all) = 0.911`, `Cov(occ) = 0.788`).

## 4. Two-Way Bootstrap CIs (Runs × Series, 5,000 Resamples, Seed 0)

- `uci` `MASE(Hurdle-only) - MASE(Hybrid)`: mean `+0.0334`, 95% CI `[+0.0212, +0.0494]` (excludes 0)
- `uci` `SPL(Mixture) - SPL(Hybrid)`: mean `-0.0098`, 95% CI `[-0.0129, -0.0069]` (excludes 0)
- `uci` `SPL(Mixture) - SPL(Soft + ACI)`: mean `+0.0146`, 95% CI `[+0.0058, +0.0246]` (excludes 0)
- `uci` `SPL(Mixture) - SPL(TSB-empirical mixture)`: mean `+0.0109`, 95% CI `[-0.0145, +0.0278]` (**includes 0**)
- `carparts` `MASE(Hurdle-only) - MASE(Hybrid)`: mean `-0.0116`, 95% CI `[-0.0246, +0.0007]` (**includes 0**)
- `carparts` `SPL(Mixture) - SPL(Hybrid)`: mean `-0.1180`, 95% CI `[-0.1310, -0.1041]` (excludes 0)
- `carparts` `SPL(Mixture) - SPL(Soft + ACI)`: mean `-0.0218`, 95% CI `[-0.0236, -0.0200]` (excludes 0)
- `carparts` `SPL(Mixture) - SPL(TSB-empirical mixture)`: mean `-0.0098`, 95% CI `[-0.0123, -0.0072]` (excludes 0)
- Note: On Car Parts MASE (`Hurdle-only − Hybrid`), one-way CIs (series-only `[-0.0166, -0.0067]`, runs-only `[-0.0231, -0.0001]`) exclude 0, whereas the two-way `(runs × series)` CI `[-0.0246, +0.0007]` crosses 0; on UCI `SPL(Mixture − TSB-empirical mixture)` (`+0.0109`), all three CIs cross 0.
