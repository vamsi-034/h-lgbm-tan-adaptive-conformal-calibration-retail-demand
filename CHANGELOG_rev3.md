# Changelog — H-LGBM-TAN Revision 3 (`rev2-rerun`)

## F1 — Rebuild Car Parts from Official Monash/Zenodo 4656022 (Snyder, Ord & Beaumont, 2012)

- **F1.1 (`code/build_carparts_snyder.py` → `data/carparts_snyder1046.csv`):**
  - Downloaded `car_parts_dataset_with_missing_values.zip` directly from Zenodo record **4656022** (`https://zenodo.org/api/records/4656022/files/car_parts_dataset_with_missing_values.zip/content`).
  - Parsed `.tsf` preserving original Monash series names and monthly timestamps `1998-01-01` to `2002-03-01` (51 months), mapping missing entries to `NaN`.
  - **Counts verified:**
    - Total series: **2,674** (expected 2,674)
    - Missing (`NaN`) cells: **6,122** (expected ~6,122)
    - Complete series (all 51 months non-missing): **2,509** (expected 2,509)
    - Snyder, Ord & Beaumont (2012, *IJF* 28(2), 485–496) subset (`>= 10` positive months, `>= 1` positive month in first 15 months, `>= 1` in last 15 months): **1,046** (expected 1,046).
  - **Dataset statistics (`data/carparts_snyder1046.csv`):**
    - Rows: `53,346` (`1,046 × 51`)
    - Overall zero share: `0.590485` (`59.05%`)
    - CV² of positive demands: `0.5613` (`ddof=1`) / `0.5612` (`ddof=0`)
    - Positive months per series: `min = 10`, `max = 38`
    - Series with >50% zeros: `758 / 1,046`
    - Sales mean / max: `0.8016` / `23`
  - **Legacy quarantine:** Moved old `data/carparts.csv` to `data/legacy/carparts_unknown_source.csv` with `data/legacy/README.md` documenting why it is unused and retained only for first-submission traceability.
- **F1.2 (Code updates):**
  - Added `min_zero_frac=None` switch to `load_carparts_csv` (`code/H_LGBM_TAN_v4.py`); keeps all 1,046 Snyder series when `min_zero_frac=None` and logs `758 of 1,046` series with >50% zeros.
  - Updated default Car Parts paths to `../data/carparts_snyder1046.csv` and default output dir to `--outdir ../results/rev3` in `H_LGBM_TAN_v4.py`, `lambda_ablation.py`, and `mixture_on_lgbm_qr.py`.
  - Added `code/car_parts_data/` to `.gitignore`.
- **F1.3 (Car Parts re-runs on `carparts_snyder1046.csv`):**
  - Single-split check (`--seeds 42 --n-origins 1`): **PASS** (`1,046` series, finite metrics across all models and Mondrian variants).
  - **Car Parts rolling-origin dates** (40,794 rows after `build_features(..., frequency="monthly")` + `dropna`, spanning `1999-01-01` .. `2002-03-01`; `val` = last 15% of training, `test_horizon` = 6 months, `seq_len` = 12):
    - Origin 1 (`2000-12-01`): `train_inner` `1999-01-01..2000-07-01` (19,874 rows), `val` `2000-08-01..2000-11-01` (4,184), `test` `2000-12-01..2001-05-01` (6,276)
    - Origin 2 (`2001-05-01`): `train_inner` `1999-01-01..2000-11-01` (24,058 rows), `val` `2000-12-01..2001-04-01` (5,230), `test` `2001-05-01..2001-10-01` (6,276)
    - Origin 3 (`2001-10-01`): `train_inner` `1999-01-01..2001-04-01` (29,288 rows), `val` `2001-05-01..2001-09-01` (5,230), `test` `2001-10-01..2002-03-01` (6,276)
  - Completed full 15-run `H_LGBM_TAN_v4.py --dataset carparts`, 45-run `lambda_ablation.py --dataset carparts` (`λ=0.1/0.5/0.9`: SPL `0.491/0.489/0.493`, MSE `2.289/2.283/2.312`), and 15-run `mixture_on_lgbm_qr.py --dataset carparts` (`Mixture on LGBM-QR` SPL `0.184`, CRPS `0.363`, Cov(all) `0.938`, Cov(occ) `0.796`).

---

## F4 — Fixed Fig. 6 (`code/plot_ts.py` → `figures/fig6_timeseries_forecast_rev3.{png,pdf}`)

- Updated `code/plot_ts.py` using `results/rev2/sample_forecast_16014.csv` (UCI not re-run):
  - Labels updated to `"Mixture coupling: $[0, Q_{0.90}]$ (one-sided 90% upper bound)"`, `"Soft + ACI: 80% interval"`, `"Point forecast ($\\hat{p}$-weighted ensemble)"`, and `"Actual demand"`.
  - Stacked two-panel layout sharing calendar date x-axis (`%d %b`, x-label `Date (2010)`): panel (a) full linear scale with annotations on `17 Sep` (500) and `29 Oct` (4,000); panel (b) zoomed `0–200` scale showing `fill_between(..., step="mid")` bands clearly.
  - Saved `figures/fig6_timeseries_forecast_rev3.png` (300 dpi) and `.pdf`, preserving `rev2` figure files.

## F2 — M5 Stage 1 Gate Miss Rate Without TAN (`code/rev3/m5_stage1_missrate.py`)

- Guarded `code/m5_run_500.py` top-level execution and `os.chdir` inside `if __name__ == "__main__":` so helpers import cleanly.
- Refactored exact Stage 1 occurrence fitting + $\theta^*$ Youden-J calibration into `fit_stage1_gate` in `code/H_LGBM_TAN_v4.py`.
- Verified exact bit-for-bit parity on UCI `(origin=0, seed=42)` against `results/rev2/run_meta/uci_o0_s42.json`: `theta = 0.303662599718`, `val_missed_frac = 0.125938763720`, `test_missed_frac = 0.381420765027` (`diff = 0.000e+00`).
- Evaluated all 15 rolling-origin splits (3 origins × seeds 42–46) on M5 (500 intermittent series, `ADI > 1.32`, 69.53% zeros) in `190.7s` (saved `results/rev3/m5_stage1_missrate_runs.csv`, `m5_stage1_missrate_summary.csv`, `log_f2_m5_stage1.txt`):
  - `theta = 0.353 ± 0.029`, `val_missed_frac = 0.222 ± 0.045`, `test_missed_frac = 0.215 ± 0.026`
  - `recall = 0.785 ± 0.026`, `precision = 0.610 ± 0.028`, `specificity = 0.699 ± 0.024`, `roc_auc = 0.826 ± 0.020`, `pr_auc = 0.744 ± 0.011`.

## F5 — TSB-Empirical Mixture Baseline (`code/rev3/tsb_mixture_baseline.py`)

- Added `_tsb_walk_forward_components` in `code/H_LGBM_TAN_v4.py` returning `(forecast, p_arr, q_arr)` aligned to walk-forward TSB with exact $p \cdot q$ decomposition (`max diff < 1e-12` verified against `_tsb_walk_forward`).
- For each dataset (`uci`, `carparts` on `data/carparts_snyder1046.csv` with `min_zero_frac=None`, `m5` 500 intermittent series) and each rolling origin (`0, 1, 2`), tuned TSB $(\alpha, \beta)$ identically on `val_df`, formed $\hat{Q}_t(\tau) = \inf\{q \ge 0 : (1-\hat{p}_t) + \hat{p}_t \hat{F}_+(q) \ge \tau\}$ using only that series' strictly positive training demands prior to the origin (falling back to pooled positive training quantiles if `< 2` positive demands: `52` series-origin pairs on UCI, `11` on Car Parts, `68` on M5), with prediction `y_hat = p_hat * q_hat`.
- Outputs written to `results/rev3/tsb_mixture_{uci,carparts,m5}_runs.csv`, `results/rev3/tsb_mixture_summary.csv`, `results/rev3/log_f5_tsbmix.txt`, and `results/rev3/predictions_tsbmix/*.csv.gz` (mean ± `ddof=0` SD across 3 deterministic origins):
  - **UCI (`23.4s`):** `MASE = 1.329 ± 0.175`, `RMSSE = 0.630 ± 0.103`, `SPL = 0.419 ± 0.021`, `CRPS = 24.48 ± 0.56`, `MIS = 230.72 ± 15.78`, `Cov(all) = 0.889 ± 0.012`, `Cov(occ) = 0.734 ± 0.011`, `Cov(tail) = 0.079 ± 0.013`, `Shortfall(tail) = 326.82 ± 103.58`
  - **Car Parts (`26.8s`):** `MASE = 0.701 ± 0.042`, `RMSSE = 0.618 ± 0.032`, `SPL = 0.193 ± 0.016`, `CRPS = 0.381 ± 0.041`, `MIS = 2.93 ± 0.24`, `Cov(all) = 0.921 ± 0.008`, `Cov(occ) = 0.742 ± 0.006`, `Cov(tail) = 0.238 ± 0.016`, `Shortfall(tail) = 2.15 ± 0.17`
  - **M5 (`685.7s`):** `MASE = 1.030 ± 0.037`, `RMSSE = 0.793 ± 0.025`, `SPL = 0.338 ± 0.010`, `CRPS = 0.566 ± 0.025`, `MIS = 4.20 ± 0.18`, `Cov(all) = 0.911 ± 0.010`, `Cov(occ) = 0.788 ± 0.002`, `Cov(tail) = 0.648 ± 0.010`, `Shortfall(tail) = 1.98 ± 0.29`.

## F3 — Combined Two-Way `(runs × series)` Bootstrap (`code/rev3/bootstrap_two_way.py`)

- Built `code/rev3/bootstrap_two_way.py` evaluating paired differences across 4 model contrasts on UCI (`rev2`, 15 runs × 200 series) and Car Parts (`rev3` Snyder 1,046, 15 runs × 1,046 series) with 5,000 bootstrap replicates (`seed=0`) under three resampling schemes (`two_way_5000`, `series_only_5000`, `runs_only_5000`), saved to `results/rev3/bootstrap_two_way.csv` (24 rows) and `results/rev3/log_f3_bootstrap.txt`:
  - `uci` `MASE(Hurdle-only) − MASE(Hybrid)`: `+0.0334`, two-way 95% CI `[+0.0212, +0.0494]` (excludes 0)
  - `uci` `SPL(Mixture) − SPL(Hybrid)`: `-0.0098`, two-way 95% CI `[-0.0129, -0.0069]` (excludes 0)
  - `uci` `SPL(Mixture) − SPL(Soft + ACI)`: `+0.0146`, two-way 95% CI `[+0.0058, +0.0246]` (excludes 0; Soft + ACI lower SPL on UCI)
  - `uci` `SPL(Mixture) − SPL(TSB-empirical mixture)`: `+0.0109`, two-way 95% CI `[-0.0145, +0.0278]` (crosses 0; both one-way CIs also cross 0)
  - `carparts` `MASE(Hurdle-only) − MASE(Hybrid)`: `-0.0116`, two-way 95% CI `[-0.0246, +0.0007]` (**crosses 0**, whereas `series_only_5000` `[-0.0166, -0.0067]` and `runs_only_5000` `[-0.0231, -0.0001]` exclude 0)
  - `carparts` `SPL(Mixture) − SPL(Hybrid)`: `-0.1180`, two-way 95% CI `[-0.1310, -0.1041]` (excludes 0)
  - `carparts` `SPL(Mixture) − SPL(Soft + ACI)`: `-0.0218`, two-way 95% CI `[-0.0236, -0.0200]` (excludes 0)
  - `carparts` `SPL(Mixture) − SPL(TSB-empirical mixture)`: `-0.0098`, two-way 95% CI `[-0.0123, -0.0072]` (excludes 0).

## F6 — Revision 3 Reports & Documentation (`code/rev3/build_rev3_reports.py`)

- Generated `results/rev3/NUMBERS_CARPARTS_OLD_vs_NEW.md` (full metric-by-metric comparison across `v1_submission`, `rev2` legacy CSV, and `rev3` Snyder 1,046 across main models, Table 5 $\lambda$ ablation, and Table 10 Mixture without TAN; differences `> 0.005` or `> 1%` for CRPS/MIS bolded).
- Generated `results/rev3/TABLES_FOR_MANUSCRIPT.md` with ready-to-copy `rev3` tables (`ddof = 0`): Tables 6, 7, 8, 5, 10, 11 (filling M5 F2 gate miss rates `0.222 ± 0.045` / `0.215 ± 0.026`), Table 5b timing/memory (`UCI rev2` & `Car Parts rev3`), Upper-Tail Coverage & Shortfall, TSB-Empirical Mixture across all 3 benchmarks, and all 24 rows of Two-Way + One-Way Bootstrap 95% CIs.
- Generated concise `results/rev3/FINDINGS_rev3.md` summarizing Snyder 1,046 findings (confirming `Hybrid + CQR` explosion, `H-LGBM-TAN (mixture)` lowest SPL, Mondrian CQR stability, and noting `Hard` / `Hurdle-only` slightly lower mean MASE with crossed-zero two-way CI vs. lower RMSSE and lower variance for `Soft`/`Hybrid`), F2 M5 Stage-1 miss rates, F5 TSB-empirical mixture comparisons, and F3 bootstrap conclusions.
- Updated `README.md` to document the Zenodo `4656022` / Snyder 1,046 Car Parts dataset build, `data/legacy/`, `results/rev2/` + `results/rev3/`, `figures/fig6_timeseries_forecast_rev3.{png,pdf}`, and `code/rev3/` scripts. Do not edit any `.docx` manuscript or response files.

## Fig. 5 regenerated (`code/fig5_coverage.py` → `figures/fig5_coverage_calibration.{png,pdf}`)

- Backed up the prior figure to `figures/legacy/fig5_coverage_calibration_v1.png`.
- Updated `code/fig5_coverage.py` to read `results/rev2/uci_results.csv` (with optional CLI path argument and `REPO_ROOT/figures/` output), preserve existing colors/order/style with population `(std)` error bars, add `Soft + Mondrian CQR` and `Hybrid + Mondrian CQR` immediately after `Hybrid + CQR`, print all plotted `Cov(all)` and `Cov(occ)` means ± `ddof=0` SDs, and export both 300 dpi `.png` and vector `.pdf` to `figures/fig5_coverage_calibration.{png,pdf}`:
  - `Hard`: `Cov(all) = 0.633 ± 0.019`, `Cov(occ) = 0.398 ± 0.076`
  - `Mixture`: `Cov(all) = 0.774 ± 0.052`, `Cov(occ) = 0.452 ± 0.092`
  - `Hybrid + CQR`: `Cov(all) = 0.712 ± 0.083`, `Cov(occ) = 0.445 ± 0.092`
  - `Soft + Mondrian CQR`: `Cov(all) = 0.695 ± 0.037`, `Cov(occ) = 0.453 ± 0.081`
  - `Hybrid + Mondrian CQR`: `Cov(all) = 0.731 ± 0.043`, `Cov(occ) = 0.443 ± 0.085`
  - `Soft + ACI (γ = 0.02)`: `Cov(all) = 0.801 ± 0.000`, `Cov(occ) = 0.627 ± 0.019`
  - `Soft + AgACI`: `Cov(all) = 0.853 ± 0.004`, `Cov(occ) = 0.671 ± 0.019`.
