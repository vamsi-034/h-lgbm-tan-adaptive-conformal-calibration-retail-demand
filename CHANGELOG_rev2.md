# Changelog — H-LGBM-TAN Revision 2 (`rev2-rerun`)

## Phase 0 — Prepare

- **Branch created:** `rev2-rerun` (branched from `main` with existing v1 submission files preserved cleanly).
- **Backup:** Copied all 13 files in `results/` to `results/v1_submission/` unchanged (`carparts_results.csv`, `combined_results.csv`, `deepar_synthetic_results.csv`, `deepar_uci_results.csv`, `lambda_ablation_carparts_results.csv`, `lambda_ablation_uci_results.csv`, `m5_results.csv`, `mixture_on_lgbm_qr_carparts_runs.csv`, `mixture_on_lgbm_qr_uci_runs.csv`, `results_summary.csv`, `stage1_diagnostics_metrics.csv`, `tft_uci_results.csv`, `uci_results.csv`).
- **Cleanup:** Deleted outdated manuscript copy `TCSST_H-LGBM-TAN_REVISED_FINAL.docx` from the repository root.
- **Gitignore:** Added `code/lightning_logs/` to `.gitignore` and ensured `code/lightning_logs` is excluded from git tracking (`git rm -r --cached --ignore-unmatch code/lightning_logs`).
- **Environment (`results/rev2_environment.txt`):**
  - OS: Windows 10/11 (`Windows-10-10.0.26300-SP0`)
  - Python: `3.11.9`
  - GPU: `NVIDIA GeForce GTX 1650`
  - CUDA (PyTorch build): `12.1` (cuDNN `90100`)
  - PyTorch: `2.5.1+cu121`
  - Key libraries: `lightgbm 4.7.0`, `xgboost 3.2.0`, `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `psutil 7.2.2`

---

## Phase 1 — Code Changes (`C1`–`C9`)

- **C1 (De-alias `gate` / explicit `all_rows` and `gate_theta`):**
  - Stored `gate_theta = (p_test >= theta).astype(float)` immediately after `coupled_output_hard`.
  - Renamed mixture return gate variable to `gate_mix`.
  - Added `assert (p_test > 0).all()` and `all_rows = np.ones_like(y_true, dtype=float)` before the CQR/ACI block.
  - Passed `all_rows` explicitly to every `apply_conformal_scale`, `adaptive_conformal_inference`, and `aggregated_aci` call, and passed `gate_theta` to every `decomposed_occurrence_coverage` call (including Mixture, Hurdle-LGBM-QR, Soft/Hybrid conformal variants, and Mondrian CQR).
- **C2 (`compute_mis` α = 0.20 + `MIS_a010`):**
  - Changed default `alpha: float = 0.20` in `compute_mis`.
  - Recorded both `MIS` (`alpha = 0.20`) and `MIS_a010` (`alpha = 0.10`) on every probabilistic model entry and added `MIS_a010` to `run_full_experiment` aggregation.
- **C3 (`test_missed_frac` & upper-tail metrics):**
  - Added `test_missed_frac` (share of positive test periods with `gate_theta == 0`) to `H-LGBM-TAN Hybrid + CQR` alongside `val_missed_frac`.
  - Computed `y_tail = np.quantile(y_train_full[y_train_full > 0], 0.90)` from training data only, and added shared `tail_metrics(y_true, q10, q90, y_tail)` (`Cov(tail)`, `Shortfall(tail)`, `n_tail`) across all probabilistic/conformal model entries.
- **C4 (Mondrian gate-stratified CQR):**
  - Added `mondrian_cqr` and `apply_mondrian` using all validation rows (including zero-demand rows) stratified by `gate_val` (`0`/`1`), evaluating both `"H-LGBM-TAN Hybrid + Mondrian CQR"` and `"H-LGBM-TAN Soft + Mondrian CQR"` with `Qn_g0` and `Qn_g1`.
  - Rationale: Reviewer 2 asked why CQR was calibrated only on positive-demand rows rather than a Mondrian/hurdle-stratified partition; absolute scores avoid `y / eps` inflation on floored zero-width intervals.
- **C5 (Split fit/inference timing & latency):**
  - Split `t_stage1_fit`, `t_stage1_pred`, `t_lgbmqr_fit`, `t_lgbmqr_pred`, `t_tan_fit`, `t_tan_val_pred`, `t_tan_pred`, `t_calib` (added `target_mask` to `predict_stage2` so val and test inference are timed separately and skip unused `train_inner` rows while producing identical outputs).
  - Recorded per-1,000-forecast latencies (`lat_stage1_ms`, `lat_tan_ms`, `lat_full_ms`), RSS/VRAM, `t_hurdle_only`, `t_full_pipeline`, and `ratio_full_vs_hurdle` in `results["_timing"]` and per-run timing CSVs.
- **C6 (Per-run predictions & metadata):**
  - Passed `origin_idx`, `n_origins`, `origin_date`, `dataset` to `run_single_split`; saved `results/rev2/predictions/{dataset}_o{origin}_s{seed}.csv.gz` (47 columns) and `results/rev2/run_meta/{dataset}_o{origin}_s{seed}.json`.
- **C7 (Fig. 6 data & plot script):**
  - Saved `results/rev2/sample_forecast_16014.csv` only for `origin_idx == n_origins - 1` and `seed == 42`.
  - Updated `code/plot_ts.py` to plot Mixture `[Q_0.10, Q_0.90]` (main band) and Soft + ACI `[Q_0.10, Q_0.90]` (lighter band), drop Hybrid + ACI, print the top-3 largest-demand dates, and export `figures/fig6_timeseries_forecast_rev2.{png,pdf}`.
- **C8 (Standardized outputs + DM export + M5 wrapper path fix):**
  - Updated `run_full_experiment` to save `results/rev2/{dataset}_results.csv`, `{dataset}_dm_tests.csv`, and `{dataset}_timing_runs.csv` across all datasets (`uci`, `carparts`, `m5`).
  - Updated `code/m5_run_500.py` to stay inside `github_repo/code` instead of `os.chdir` into the old scratch workspace.
- **C9 (Car Parts provenance script `code/convert_carparts.py`):**
  - Added `code/convert_carparts.py` to parse the Monash `.tsf` archive (`car_parts_dataset_without_missing_values.tsf`) into long format (`series_id, date, sales`) and check vector/rule equivalence against `data/carparts.csv` without modifying `data/carparts.csv`.
  - **Source findings:** The Monash `.tsf` contains **2,674** monthly series (`1998-01` to `2002-03`, 51 months each; header notes missing values in the original R `expsmooth` release were replaced with zeros; `mean = 0.4854`, `max = 52`, `zero_frac = 0.7591`; rule `>50% zeros` yields 2,383 series). `data/carparts.csv` contains **1,046** series × 51 months (`mean = 2.2494`, `max = 91`, `zero_frac = 0.7762`, nonzero count range 3–23). Value-vector comparison found **0 / 1,046 exact series-vector matches** and **0 / 1,046 sorted-multiset matches** against the Monash `.tsf`, and no candidate filtering rule reproduced the 1,046 series (`carparts.zip` from 2026-08-31 was a 763-byte HTTP 403 error page). Per rev2 rules, `data/carparts.csv` was left untouched.

---

## Phase 2 — Single-Split Verification (`uci`, origin 0, seed 42)

- **C1 equivalence check vs pre-C1 run:** All 22 pre-existing rows matched pre-C1 to `< 1e-6` on `MASE`, `RMSSE`, `SPL`, `CRPS`, `Cov(all)`, `Cov(occ)`. **PASS**.
- **`MIS_a010` vs pre-C1 `MIS`:** Matched to `< 1e-6` (e.g. `H-LGBM-TAN + ACI`: `MIS_a010 = 439.614081` vs corrected `MIS (a=0.20) = 240.959687`). **PASS**.
- **New metrics & diagnostics:** `test_missed_frac = 0.381` (vs `val_missed_frac = 0.126`); `Hybrid + Mondrian CQR` (`Qn_g0 = 0.000`, `Qn_g1 = 2.369`, `SPL = 0.482`, `Cov(all) = 0.791`, `Cov(occ) = 0.566`) and `Soft + Mondrian CQR` (`Qn_g0 = 0.105`, `Qn_g1 = 1.573`, `SPL = 0.464`, `Cov(all) = 0.749`, `Cov(occ) = 0.583`) finite with zero explosion. **PASS**.
- **Artifacts written:** `results/rev2/predictions/uci_o0_s42.csv.gz` (18,000 rows × 47 cols) and `results/rev2/run_meta/uci_o0_s42.json` verified. **PASS**.

---

## Phase 3 — Full Runs

- **UCI Online Retail II (3 origins × 5 seeds = 15 runs):** Completed cleanly (`results/rev2/uci_results.csv`, `uci_dm_tests.csv`, `uci_timing_runs.csv`, `log_uci.txt`, 15 `predictions/uci_o*_s*.csv.gz`, 15 `run_meta/uci_o*_s*.json`).
- **Car Parts (3 origins × 5 seeds = 15 runs):** Completed cleanly (`results/rev2/carparts_results.csv`, `carparts_dm_tests.csv`, `carparts_timing_runs.csv`, `log_carparts.txt`, 15 `predictions/carparts_o*_s*.csv.gz`, 15 `run_meta/carparts_o*_s*.json`, Total 1136.7s). Exact 0.0000 difference across all existing models and metrics relative to `results/v1_submission/carparts_results.csv`.
- **M5 (`m5_run_500.py`):** **Skipped** per author instruction due to multi-hour runtime (~45,000 test rows/split pure-Python ACI loops).

---

## Phase 4 — Post-Processing & Reports

- **P1 (`code/rev2/cluster_bootstrap.py` → `results/rev2/bootstrap_cluster.csv`):**
  - 5,000 series-level cluster bootstrap resamples (`seed = 0`, percentile 95% CI) compared alongside 5,000-resample i.i.d. 15-run bootstrap for `uci` and `carparts`. All CIs exclude zero:
    - `uci` MASE(`Hurdle-only − Hybrid`): `+0.0334`, cluster 95% CI `[+0.0216, +0.0478]` (vs i.i.d. `[+0.0296, +0.0373]`)
    - `carparts` MASE(`Hurdle-only − Hybrid`): `+0.0572`, cluster 95% CI `[+0.0545, +0.0600]` (vs i.i.d. `[+0.0116, +0.1048]`)
- **P2 (`results/rev2/table5b_timing.csv`):**
  - Separated fit, predict, calibration, memory, per-1,000-forecast latency (`Stage 1 = 16.11 ms` UCI / `17.76 ms` Car Parts; `TAN = 1,476.7 ms` UCI / `1,482.0 ms` Car Parts), and Full/Hurdle ratio (`48.59x` UCI / `23.19x` Car Parts).
- **C7 (`figures/fig6_timeseries_forecast_rev2.{png,pdf}`, `results/rev2/sample_forecast_16014.csv`):**
  - Top 3 largest-demand dates in the plotted 60-day window (UCI item 16014, final rolling origin, seed 42):
    - **Day 48 (`2010-10-29`):** actual = `4,000`, `point_hybrid = 27.65`, Mixture `[0.00, 66.64]`, Soft + ACI `[0.00, 41.09]`
    - **Day 6 (`2010-09-17`):** actual = `500`, `point_hybrid = 4.21`, Mixture `[0.00, 5.05]`, Soft + ACI `[0.00, 11.76]`
    - **Day 45 (`2010-10-26`):** actual = `100`, `point_hybrid = 3.69`, Mixture `[0.00, 56.83]`, Soft + ACI `[0.00, 36.78]`
- **P3 & P4 (`results/rev2/NUMBERS_OLD_vs_NEW.md`, `results/rev2/FINDINGS.md`):**
  - Generated complete `v1_submission` vs `rev2` tables (`ddof = 0`), new metric tables (`MIS` at αₘ = 0.20, `Cov(tail)`, `Shortfall(tail)`, `n_tail`, Mondrian CQR, `test_missed_frac`), and factual findings summary. Both Hybrid + Mondrian CQR and Soft + Mondrian CQR remained finite without explosion on both UCI and Car Parts.


