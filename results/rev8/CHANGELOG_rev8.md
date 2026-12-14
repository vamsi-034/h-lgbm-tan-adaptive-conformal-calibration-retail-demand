# Revision 8 Changelog (`rev8` — Separate Tuning & Calibration Halves + Second-Round Analyses)

## Part 1 — Code Changes (`code/H_LGBM_TAN_v4.py`, `code/m5_run_500.py`, `code/plot_ts.py`)
- **`code/H_LGBM_TAN_v4.py`:**
  - `CONFIG`: Added `"cal_share_of_val": 0.5` (second half of validation dates assigned to calibration).
  - `rolling_origin_splits`: Split `val_dates` chronologically into `tune_dates` (`val_tune`) and `cal_dates` (`val_cal`) (`assert len(tune_dates) > 0 and len(cal_dates) > 0`), while preserving the existing `"val"` key unchanged.
  - `SequenceDataset`: Added optional `target_dates=None` filter (`pd.Timestamp(g["date"].iloc[t]) not in target_dates`) so validation lookback sequences can draw input history from preceding training dates.
  - `train_stage2`: Built `val_ds` from `hist = concat([train_df, val_df])` with `target_dates=set(pd.to_datetime(val_df["date"]).tolist())`, printed `len(val_ds)` (non-zero across all datasets, including Car Parts where `len(val_ds) = 807, 1038, 1065` across the 3 origins vs `0` before this change), and recorded `model.epochs_run`, `model.best_epoch`, and `model.n_val_seq`.
  - **Stage-1 gate (`fit_stage1_gate` & `fit_stage1_gate_rev8`):** Kept `fit_stage1_gate` unchanged for legacy caller `code/rev3/m5_stage1_missrate.py`. Added `fit_stage1_gate_rev8(train_inner, tune_df, cal_df, test_df, feature_cols, seed)` which fits the Stage-1 classifier on `train_inner`, optimizes Youden threshold `theta` on `tune_df`, and returns occurrence probabilities on `cal_df` and `test_df`.
  - `run_single_split`: Added `tune_df=None` with strict chronological assertion `tune_df["date"].max() < val_df["date"].min() <= val_df["date"].max() < test_df["date"].min()`, where `val_df` is the calibration part (`val_cal`). Moved Croston/SBA/TSB `tune_baseline_alpha`, `fit_stage1_gate_rev8` threshold tuning, `tune_ensemble_weight`, and `train_stage2(..., val_df=tune_df)` early stopping onto `tune_df`, while keeping `naive_probabilistic_baseline` and all conformal/ACI calibration on `val_df` (`val_cal`). *(Legacy note: `code/m5_benchmark.py` calls `run_single_split` without `tune_df` and is not supported from `rev8` onward.)*
  - `run_full_experiment`: Updated split call to pass `val_df=split["val_cal"]` and `tune_df=split["val_tune"]`, and logged `len(s['val_tune'])` and `len(s['val_cal'])`.
  - Stored `calibration/{dataset}_o{origin}_s{seed}.csv.gz` (`y`, `p_hat`, `gate_theta`, raw/hybrid/soft `q10/q50/q90`), `series_stats/{dataset}_o{origin}.csv` (Syntetos–Boylan classification on `train_full`), and `run_meta` keys (`n_tune_dates`, `n_cal_dates`, `tune_first_date`, `cal_first_date`, `cal_last_date`, `tan_epochs_run`, `tan_best_epoch`, `tan_n_tune_seq`).
- **`code/m5_run_500.py` & `code/plot_ts.py`:** Updated `outdir` / `csv_file` paths from `rev7` to `rev8`.

## Parts 2–6 — Runs, Analyses, Block Bootstrap & Fig. 3
- **Part 2 Smoke Test (`python code/H_LGBM_TAN_v4.py --dataset uci --seeds 42 --n-origins 1 --outdir results/rev8_smoke`):**
  - Exited `0` in `145.6s`; wrote `predictions/`, `calibration/`, `series_stats/`, and `run_meta/`.
  - `uci_o0_s42.json`: `n_tune_dates = 16`, `n_cal_dates = 16`, `tan_n_tune_seq = 870`, `tan_epochs_run = 17`, `tan_best_epoch = 11`, `tune_first_date = 2010-06-22` < `cal_first_date = 2010-07-08` < `cal_last_date = 2010-07-23` < `origin_date = 2010-07-24`.
  - `calibration/uci_o0_s42.csv.gz`: `3200` rows (`16 × 200`), `0` missing values across `q*` columns. Temporary `results/rev8_smoke/` deleted after verification.
- **Part 3 Full Runs (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`, `results/rev8/`):**
  - `python code/H_LGBM_TAN_v4.py --dataset uci --outdir results/rev8` (`1986.4s`, `0` errors)
  - `python code/H_LGBM_TAN_v4.py --dataset carparts --outdir results/rev8` (`796.1s`, `0` errors)
  - `python code/m5_run_500.py` (`20548.9s` / `5.7 hours`, `0` errors)
  - Outputs: `15` prediction `.csv.gz`, `15` calibration `.csv.gz`, `15` `run_meta` `.json`, `3` `series_stats` `.csv`, and `{dataset}_{results,dm_tests,timing_runs}.csv` per dataset, plus `sample_forecast_16014.csv`.
- **Part 4 Analyses (`code/rev8_analyses.py` copied unchanged; `python code/rev8_analyses.py --rev rev8`):**
  - `[check]` max `|diff|` across `uci`, `carparts`, `m5` = `5.33e-15` -> `[check] PASSED`.
  - `[c6]` max `|recomputed q0.90 - stored q90_mixture|` = `1.40e-05` (`< 1e-4`).
  - Wrote `c4_missed_occurrences`, `c6_mixture_80`, `c9_per_series_aci`, `c13_upper_bound_by_demand_size`, `c8_calibration_size`, `c8_sparsity_class`, and `c8_drift_halves` (each with a `_mean.csv` twin) under `results/rev8/analyses/`.
- **Part 5 Block Bootstrap (`code/block_bootstrap_rev8.py` -> `results/rev8/block_bootstrap_rev8.csv`):**
  - Copied `code/block_bootstrap_rev7.py`, updated `R7` and `OUT` paths to `rev8` / `block_bootstrap_rev8.csv`, and executed `python code/block_bootstrap_rev8.py` (`15` rows: `blocks = 10` UCI, `8` Car Parts, `21` M5).
- **Part 6 Fig. 3 (`python code/plot_ts.py`):**
  - Regenerated `figures/fig6_timeseries_forecast_rev3.png` (`353,952` bytes) and `figures/fig6_timeseries_forecast_rev3.pdf` (`48,423` bytes) from `results/rev8/sample_forecast_16014.csv`.

---

## Part 7 — Verification Report (`rev7` → `rev8`)

### 7.1 Stage 1 `p_hat` Identity Check (Matched on `series_id, date` Across All 45 Files)
- **UCI (`15` files):** `max |p_hat(rev8) - p_hat(rev7)| = 0.000000e+00`
- **Car Parts (`15` files):** `max |p_hat(rev8) - p_hat(rev7)| = 0.000000e+00`
- **M5 (`15` files):** `max |p_hat(rev8) - p_hat(rev7)| = 0.000000e+00`

### 7.2 Design Changes (`mean ± ddof = 0 sd` Across 15 Runs per Dataset)

| Dataset | `theta` (`rev7 → rev8`) | `w` (`rev7 → rev8`) | `n_tune_dates` | `n_cal_dates` | `tan_epochs_run` | `tan_best_epoch` | `tan_n_tune_seq` |
|---|---|---|---|---|---|---|---|
| UCI | `0.2691 ± 0.0334 → 0.2619 ± 0.0363` | `0.3500 ± 0.4612 → 0.6433 ± 0.4434` | `17.33 ± 1.25` | `18.00 ± 1.63` | `14.87 ± 4.21` | `8.87 ± 4.21` | `997.67 ± 108.40` |
| Car Parts | `0.3893 ± 0.0110 → 0.3897 ± 0.0151` | `0.5900 ± 0.2325 → 0.6033 ± 0.4303` | `2.67 ± 0.47` | `2.00 ± 0.00` | `22.60 ± 8.62` | `16.60 ± 8.62` | `970.00 ± 115.78` |
| M5 | `0.3533 ± 0.0287 → 0.3538 ± 0.0221` | `0.6800 ± 0.1503 → 0.6800 ± 0.1166` | `111.67 ± 20.42` | `111.67 ± 20.82` | `17.87 ± 3.61` | `11.87 ± 3.61` | `19578.33 ± 5248.58` |

### 7.3 Main Comparison Table ([TABLE_rev8_vs_rev7.md](TABLE_rev8_vs_rev7.md), `rev7 → rev8`)

#### UCI Online Retail

| Model | MASE | SPL | Cov(all) | Cov(occ) | Cov(tail) |
|---|---|---|---|---|---|
| Croston | 1.309 ± 0.091 → 1.309 ± 0.091 | — | — | — | — |
| SBA | 1.298 ± 0.091 → 1.298 ± 0.091 | — | — | — | — |
| TSB | 1.329 ± 0.175 → 1.332 ± 0.171 | — | — | — | — |
| Hurdle-only | 0.977 ± 0.068 → 0.963 ± 0.089 | — | — | — | — |
| H-LGBM-TAN (hybrid) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.440 ± 0.033 → 0.441 ± 0.034 | 0.633 ± 0.019 → 0.634 ± 0.017 | 0.398 ± 0.076 → 0.401 ± 0.074 | 0.066 ± 0.030 → 0.078 ± 0.037 |
| H-LGBM-TAN (mixture) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.430 ± 0.031 → 0.430 ± 0.032 | 0.774 ± 0.052 → 0.776 ± 0.050 | 0.452 ± 0.092 → 0.456 ± 0.090 | 0.045 ± 0.029 → 0.054 ± 0.029 |
| H-LGBM-TAN + ACI | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.410 ± 0.040 → 0.410 ± 0.041 | 0.739 ± 0.004 → 0.739 ± 0.002 | 0.551 ± 0.024 → 0.556 ± 0.023 | 0.032 ± 0.030 → 0.035 ± 0.022 |
| H-LGBM-TAN Hybrid + CQR | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.439 ± 0.033 → 0.439 ± 0.033 | 0.712 ± 0.083 → 0.726 ± 0.088 | 0.445 ± 0.092 → 0.444 ± 0.091 | 0.077 ± 0.035 → 0.088 ± 0.036 |
| H-LGBM-TAN Hybrid + Mondrian CQR | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.438 ± 0.033 → 0.439 ± 0.033 | 0.731 ± 0.043 → 0.732 ± 0.040 | 0.443 ± 0.085 → 0.446 ± 0.085 | 0.070 ± 0.031 → 0.081 ± 0.038 |
| H-LGBM-TAN Soft + Mondrian CQR | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.426 ± 0.033 → 0.426 ± 0.033 | 0.695 ± 0.037 → 0.694 ± 0.037 | 0.453 ± 0.081 → 0.457 ± 0.079 | 0.017 ± 0.020 → 0.021 ± 0.015 |
| H-LGBM-TAN Hybrid + Pooled additive CQR (positive days) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.437 ± 0.033 → 0.437 ± 0.034 | 0.694 ± 0.041 → 0.695 ± 0.045 | 0.475 ± 0.080 → 0.471 ± 0.077 | 0.068 ± 0.031 → 0.079 ± 0.037 |
| H-LGBM-TAN Soft + Pooled additive CQR (positive days) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.419 ± 0.035 → 0.420 ± 0.037 | 0.804 ± 0.032 → 0.783 ± 0.065 | 0.550 ± 0.049 → 0.535 ± 0.052 | 0.019 ± 0.021 → 0.023 ± 0.014 |
| H-LGBM-TAN Hybrid + Additive ACI (positive days) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.410 ± 0.040 → 0.411 ± 0.040 | 0.810 ± 0.034 → 0.814 ± 0.033 | 0.737 ± 0.010 → 0.736 ± 0.009 | 0.070 ± 0.032 → 0.080 ± 0.037 |
| H-LGBM-TAN Soft + Additive ACI (positive days) | 0.943 ± 0.074 → 0.940 ± 0.078 | 0.401 ± 0.038 → 0.401 ± 0.039 | 0.888 ± 0.028 → 0.889 ± 0.016 | 0.749 ± 0.011 → 0.748 ± 0.009 | 0.024 ± 0.024 → 0.029 ± 0.017 |

#### Car Parts (Snyder 1,046)

| Model | MASE | SPL | Cov(all) | Cov(occ) | Cov(tail) |
|---|---|---|---|---|---|
| Croston | 0.766 ± 0.029 → 0.766 ± 0.029 | — | — | — | — |
| SBA | 0.719 ± 0.031 → 0.719 ± 0.031 | — | — | — | — |
| TSB | 0.701 ± 0.042 → 0.701 ± 0.042 | — | — | — | — |
| Hurdle-only | 0.582 ± 0.066 → 0.584 ± 0.061 | — | — | — | — |
| H-LGBM-TAN (hybrid) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.301 ± 0.036 → 0.299 ± 0.031 | 0.587 ± 0.068 → 0.585 ± 0.047 | 0.336 ± 0.078 → 0.332 ± 0.097 | 0.068 ± 0.016 → 0.076 ± 0.031 |
| H-LGBM-TAN (mixture) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.183 ± 0.013 → 0.182 ± 0.013 | 0.935 ± 0.011 → 0.930 ± 0.013 | 0.785 ± 0.027 → 0.772 ± 0.023 | 0.148 ± 0.045 → 0.074 ± 0.057 |
| H-LGBM-TAN + ACI | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.219 ± 0.011 → 0.216 ± 0.010 | 0.637 ± 0.095 → 0.659 ± 0.078 | 0.600 ± 0.033 → 0.590 ± 0.030 | 0.055 ± 0.031 → 0.042 ± 0.026 |
| H-LGBM-TAN Hybrid + CQR | 0.594 ± 0.046 → 0.594 ± 0.046 | 26.572 ± 8.844 → 32.238 ± 12.800 | 0.946 ± 0.014 → 0.955 ± 0.015 | 0.821 ± 0.046 → 0.847 ± 0.059 | 0.520 ± 0.088 → 0.517 ± 0.080 |
| H-LGBM-TAN Hybrid + Mondrian CQR | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.213 ± 0.024 → 0.210 ± 0.020 | 0.869 ± 0.047 → 0.871 ± 0.040 | 0.780 ± 0.021 → 0.781 ± 0.024 | 0.212 ± 0.065 → 0.232 ± 0.077 |
| H-LGBM-TAN Soft + Mondrian CQR | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.208 ± 0.011 → 0.204 ± 0.011 | 0.827 ± 0.023 → 0.828 ± 0.014 | 0.670 ± 0.011 → 0.664 ± 0.012 | 0.028 ± 0.023 → 0.015 ± 0.013 |
| H-LGBM-TAN Hybrid + Pooled additive CQR (positive days) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.218 ± 0.022 → 0.215 ± 0.023 | 0.915 ± 0.064 → 0.946 ± 0.038 | 0.826 ± 0.058 → 0.860 ± 0.066 | 0.305 ± 0.094 → 0.326 ± 0.079 |
| H-LGBM-TAN Soft + Pooled additive CQR (positive days) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.208 ± 0.009 → 0.206 ± 0.009 | 0.925 ± 0.013 → 0.933 ± 0.008 | 0.777 ± 0.023 → 0.781 ± 0.023 | 0.042 ± 0.027 → 0.025 ± 0.018 |
| H-LGBM-TAN Hybrid + Additive ACI (positive days) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.221 ± 0.020 → 0.219 ± 0.017 | 0.932 ± 0.059 → 0.965 ± 0.015 | 0.871 ± 0.042 → 0.899 ± 0.030 | 0.328 ± 0.078 → 0.354 ± 0.060 |
| H-LGBM-TAN Soft + Additive ACI (positive days) | 0.594 ± 0.046 → 0.594 ± 0.046 | 0.209 ± 0.009 → 0.206 ± 0.008 | 0.934 ± 0.010 → 0.939 ± 0.008 | 0.803 ± 0.016 → 0.800 ± 0.013 | 0.045 ± 0.030 → 0.029 ± 0.020 |

#### M5 (500 Series)

| Model | MASE | SPL | Cov(all) | Cov(occ) | Cov(tail) |
|---|---|---|---|---|---|
| Croston | 1.153 ± 0.042 → 1.153 ± 0.042 | — | — | — | — |
| SBA | 1.146 ± 0.037 → 1.141 ± 0.036 | — | — | — | — |
| TSB | 1.030 ± 0.037 → 1.030 ± 0.037 | — | — | — | — |
| Hurdle-only | 0.954 ± 0.028 → 0.953 ± 0.030 | — | — | — | — |
| H-LGBM-TAN (hybrid) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.387 ± 0.006 → 0.385 ± 0.007 | 0.668 ± 0.027 → 0.661 ± 0.030 | 0.617 ± 0.067 → 0.595 ± 0.073 | 0.632 ± 0.031 → 0.619 ± 0.049 |
| H-LGBM-TAN (mixture) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.299 ± 0.010 → 0.299 ± 0.010 | 0.918 ± 0.009 → 0.918 ± 0.010 | 0.786 ± 0.016 → 0.785 ± 0.021 | 0.616 ± 0.032 → 0.604 ± 0.049 |
| H-LGBM-TAN + ACI | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.336 ± 0.011 → 0.335 ± 0.013 | 0.795 ± 0.002 → 0.795 ± 0.002 | 0.736 ± 0.017 → 0.735 ± 0.019 | 0.842 ± 0.015 → 0.836 ± 0.021 |
| H-LGBM-TAN Hybrid + CQR | 0.944 ± 0.036 → 0.944 ± 0.035 | 48.001 ± 33.809 → 47.107 ± 33.372 | 0.923 ± 0.077 → 0.928 ± 0.073 | 0.888 ± 0.076 → 0.889 ± 0.076 | 0.929 ± 0.078 → 0.935 ± 0.070 |
| H-LGBM-TAN Hybrid + Mondrian CQR | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.341 ± 0.009 → 0.340 ± 0.010 | 0.825 ± 0.021 → 0.825 ± 0.019 | 0.744 ± 0.024 → 0.742 ± 0.021 | 0.689 ± 0.027 → 0.676 ± 0.044 |
| H-LGBM-TAN Soft + Mondrian CQR | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.315 ± 0.010 → 0.315 ± 0.009 | 0.786 ± 0.002 → 0.788 ± 0.001 | 0.661 ± 0.017 → 0.658 ± 0.021 | 0.587 ± 0.032 → 0.576 ± 0.046 |
| H-LGBM-TAN Hybrid + Pooled additive CQR (positive days) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.330 ± 0.008 → 0.328 ± 0.009 | 0.919 ± 0.035 → 0.908 ± 0.043 | 0.905 ± 0.008 → 0.903 ± 0.006 | 0.690 ± 0.027 → 0.677 ± 0.043 |
| H-LGBM-TAN Soft + Pooled additive CQR (positive days) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.315 ± 0.010 → 0.316 ± 0.009 | 0.919 ± 0.008 → 0.923 ± 0.007 | 0.804 ± 0.002 → 0.809 ± 0.004 | 0.598 ± 0.030 → 0.590 ± 0.040 |
| H-LGBM-TAN Hybrid + Additive ACI (positive days) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.330 ± 0.008 → 0.328 ± 0.009 | 0.919 ± 0.035 → 0.908 ± 0.043 | 0.905 ± 0.008 → 0.903 ± 0.006 | 0.690 ± 0.027 → 0.677 ± 0.043 |
| H-LGBM-TAN Soft + Additive ACI (positive days) | 0.944 ± 0.036 → 0.944 ± 0.035 | 0.315 ± 0.009 → 0.316 ± 0.009 | 0.919 ± 0.008 → 0.923 ± 0.007 | 0.804 ± 0.002 → 0.809 ± 0.004 | 0.598 ± 0.030 → 0.590 ± 0.040 |
