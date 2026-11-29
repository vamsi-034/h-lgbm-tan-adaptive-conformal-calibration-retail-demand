# Revision 7 Changelog (`rev7` — Calendar-Order ACI Without Look-Ahead)

## Scope & Code Changes
- **`code/H_LGBM_TAN_v4.py`:**
  - Added `_day_blocks(dates)`, `aci_calendar(...)`, and `agaci_calendar(...)` directly after `additive_aci_positive(...)`. Each test date is processed in ascending calendar order: the current shift `Q` (or weighted `Q_mix`) is applied to all rows of that date before demands are revealed, then updating rows (`all rows` for standard ACI/AgACI; `y > 0` for `positive_only=True`) append their nonconformity scores, `alpha_t` takes one step per calendar date using that date's miscoverage rate, and `Q` is recomputed for the next date.
  - Updated `run_single_split` to extract `dates_test = pd.to_datetime(test_df["date"]).values` (`assert len(dates_test) == len(y_true)`), switch `H-LGBM-TAN + ACI`, the `gamma` sweep (`0.001, 0.005, 0.01, 0.02, 0.05, 0.10`), `H-LGBM-TAN + AgACI`, `H-LGBM-TAN Hybrid + ACI`, `H-LGBM-TAN Hybrid + Additive ACI (positive days)`, and `H-LGBM-TAN Soft + Additive ACI (positive days)` to calendar order (`aci_calendar` / `agaci_calendar`), while preserving the earlier series-order runs under the five explicit `(series order)` model names in `model_names`.
  - Updated per-row prediction exports so `q10_soft_aci`, `q90_soft_aci`, `q10_soft_agaci`, `q90_soft_agaci`, `q10_hyb_aci`, `q90_hyb_aci`, and `q{10,90}_{hybrid,soft}_addaci_pos` store calendar-order bounds, and added `q{10,90}_{soft_aci,soft_agaci,hyb_aci}_so` for series-order comparison.
- **`code/m5_run_500.py`:** Set `outdir` to `results/rev7` (`pipeline.run_full_experiment(dataset="m5", m5_dir="m5_data", outdir=...)`), generating the full 15-run M5 per-row forecast files, `run_meta` JSONs, `Mondrian CQR`, `Pooled additive CQR`, and calendar/series ACI variants on all 500 sampled series.
- **`code/plot_ts.py` & Fig. 3:** Pointed `csv_file` to `results/rev7/sample_forecast_16014.csv` and regenerated `figures/fig6_timeseries_forecast_rev3.png` and `.pdf` (displaying calendar-order `Soft + ACI` alongside `Mixture`).
- **Execution (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`):**
  - UCI: `2719.7s` (`15` runs × `18,000` rows, `90` test dates/run)
  - Car Parts: `1463.8s` (`15` runs × `6,276` rows, `6` monthly test dates/run)
  - M5 (`500` series): `20074.6s` (`5.6 hours`, `15` runs × `45,000` rows, `90` test dates/run)

---

## Step 3 Checks

### Check 1 — Non-ACI Rows Unchanged (`rev7` vs `rev6`, UCI & Car Parts)
- **Summary CSVs (`19` shared non-ACI models per dataset):** Every deterministic column (`MASE (mean)`, `MASE (std)`, `RMSSE`, `SPL`, `CRPS`, `MIS`, `MIS_a010`, `SPEC`, `Cov(all)`, `Cov(occ)`, `Cov(tail)`, `Shortfall(tail)`, `n_tail`, `Qn`, `Qn_g0`, `Qn_g1`, `val_missed_frac`, `test_missed_frac`) matches `results/rev6/` with **`max_abs_diff = 0.000000000000`** on both **UCI** and **Car Parts** (`val_occ_cov_raw` is `NaN` in both).
- Only the unseeded `scipy.stats.bootstrap(..., n_resamples=2000)` 95% CIs on `MASE` vary slightly between runs:
  - **UCI:** `MASE (ci_low)` max diff = `0.008138` at `'SBA'` (`rev6 = 1.252545`, `rev7 = 1.244407`); `MASE (ci_high)` max diff = `0.006132` at `'TSB'` (`rev6 = 1.431353`, `rev7 = 1.425220`).
  - **Car Parts:** `MASE (ci_low)` max diff = `0.002849` at `'Naive Prob.'` (`rev6 = 0.821411`, `rev7 = 0.818562`); `MASE (ci_high)` max diff = `0.001901` at `'H-LGBM-TAN (hard)'` (`rev6 = 0.611975`, `rev7 = 0.613876`).
- **Per-row prediction files (`30` files: `15` UCI + `15` Car Parts):** Max absolute difference across all shared non-ACI numeric columns = **`0.0`**.

### Check 2 — Series-Order Rows Reproduce `rev6`
- Across all `5` paired series-order configurations (`H-LGBM-TAN + ACI (series order)`, `H-LGBM-TAN + AgACI (series order)`, `H-LGBM-TAN Hybrid + ACI (series order)`, `H-LGBM-TAN Hybrid + Additive ACI (positive days, series order)`, `H-LGBM-TAN Soft + Additive ACI (positive days, series order)`) vs the original `rev6` rows:
  - **Deterministic CSV columns:** `max_abs_diff = 0.000000000000` on both **UCI** and **Car Parts** (max unseeded `MASE` bootstrap CI diff: `0.003618` UCI, `0.001336` Car Parts).
  - **Per-row prediction columns (`q{10,90}_{soft_aci,soft_agaci,hyb_aci}_so` vs `rev6` `q{10,90}_{soft_aci,soft_agaci,hyb_aci}` across all `30` files):** `max_abs_diff = 0.0`.

### Check 3 — No Look-Ahead (Single Shift Value per Calendar Date)
Verified on both the representative `o0_s42` run per dataset and **all `45` per-row prediction files** (`groupby("date")` uniqueness after rounding to 4 decimals):
- **Hybrid Additive ACI (`q90_hybrid_addaci_pos - q90_hybrid_pooladd_pos`):** **`0`** violating dates on representative `o0_s42` runs (`uci_o0_s42`: `0 / 90` dates, `carparts_o0_s42`: `0 / 6` dates, `m5_o0_s42`: `0 / 90` dates) and **`0`** violating dates summed across all `45` runs (`0 / 1350` UCI dates, `0 / 90` Car Parts dates, `0 / 1350` M5 dates).
- **Soft Additive ACI (`q90_soft_addaci_pos - q90_soft_pooladd_pos`):** **`0`** violating dates on representative `o0_s42` runs and **`0`** violating dates across all `45` runs.
- **Soft + ACI (`(q90_soft_aci - q90_soft_cqr) / max(q90_soft_cqr - q10_soft_cqr, 0.001)`):** **`0`** violating dates on representative `o0_s42` runs and **`0`** violating dates across all `45` runs.

### Check 4 — Update Count (`n_updates == (y > 0).sum()`)
Verified across all **`45` runs** (`15` UCI + `15` Car Parts + `15` M5) on both Hybrid and Soft `Additive ACI (positive days)` in `run_meta/*.json`:
- **Mismatches:** **`0`** across all `90` metadata counters (`45` Hybrid + `45` Soft).
- Representative `o0_s42` counts:
  - **UCI (`uci_o0_s42`):** `(y > 0).sum() = 6405`, `hybrid_addaci_pos_n_updates = 6405`, `soft_addaci_pos_n_updates = 6405` (15-run mean: `7334.67 ± 771.89`).
  - **Car Parts (`carparts_o0_s42`):** `(y > 0).sum() = 2157`, `hybrid_addaci_pos_n_updates = 2157`, `soft_addaci_pos_n_updates = 2157` (15-run mean: `1909.67 ± 220.27`).
  - **M5 (`m5_o0_s42`):** `(y > 0).sum() = 14859`, `hybrid_addaci_pos_n_updates = 14859`, `soft_addaci_pos_n_updates = 14859` (15-run mean: `16880.67 ± 1649.73`).

### Check 5 — M5 `rev7` vs `results/m5_results.csv` (`13` Shared Non-ACI Rows)
Largest absolute mean differences between `results/rev7/m5_results.csv` and `results/m5_results.csv`:

| Metric | Max \|diff\| (All 13 Non-ACI Rows) | Row (All 13) | rev7 vs Earlier | Max \|diff\| (Excl. Hard / Hybrid / Hybrid+CQR) | Row (Excl.) |
|---|---|---|---|---|---|
| `MASE` | `0.001295` | `Plain Ens.` | `1.026864` vs `1.028159` | `0.001295` | `Plain Ens.` |
| `RMSSE` | `0.000743` | `H-LGBM-TAN (soft)` | `0.780450` vs `0.779707` | `0.000743` | `H-LGBM-TAN (soft)` |
| `SPL` | `0.384545` | `H-LGBM-TAN Hybrid + CQR` | `48.001431` vs `48.385975` | `0.000887` | `H-LGBM-TAN (soft)` |
| `CRPS` | `0.666630` | `H-LGBM-TAN Hybrid + CQR` | `81.438394` vs `82.105024` | `0.001477` | `H-LGBM-TAN (soft)` |
| `Cov(all)` | `0.016323` | `H-LGBM-TAN (hard)` / `(hybrid)` | `0.667557` vs `0.683880` | `0.001274` | `H-LGBM-TAN (soft)` |
| `Cov(occ)` | `0.042190` | `H-LGBM-TAN (hard)` / `(hybrid)` | `0.616525` vs `0.658716` | `0.003092` | `H-LGBM-TAN (mixture)` |

- **Notes:**
  - `Croston`, `SBA`, `TSB`, `Naive Prob.`, and `Hurdle-LGBM-QR` match `results/m5_results.csv` to **`0.0000`** on every metric above (`MASE`, `RMSSE`, `SPL`, `CRPS`, `Cov(all)`, `Cov(occ)`), and `rev7` `MIS_a010` matches `results/m5_results.csv` `MIS` to `0.0000` (`Naive Prob.`: `9.5612`, `Hurdle-LGBM-QR`: `9.3790`). Stage-1 LightGBM classification and `gate_theta` are bit-identical (`theta = 0.3533 ± 0.0287`, `val_missed_frac = 0.2223 ± 0.0453`, `test_missed_frac = 0.2146 ± 0.0257`, matching `results/rev3/FINDINGS_rev3.md`).
  - `Plain Ens.`, `Hurdle-only`, `H-LGBM-TAN (soft)`, `+ CQR`, and `(mixture)` all stay within `<= 0.0031` (`<= 0.0015` except `(mixture)` `Cov(occ)` at `0.003092`), consistent with environment/GPU variation (`Plain Ens.` XGBoost `MASE -0.0013` and Stage-2 CUDA `TemporalAttentionQuantileNet` training without `torch.use_deterministic_algorithms`).
  - Only uncalibrated `H-LGBM-TAN (hard)/(hybrid)` coverage (`Cov(all)` `-0.0163`, `Cov(occ)` `-0.0422`, with `SPL` differing by `+0.0006`) and `H-LGBM-TAN Hybrid + CQR` (`SPL` `-0.3845`, `CRPS` `-0.6666`, while `Cov(occ)` matches at `0.8883` vs `0.8885`) exceed `0.003`, because tiny Stage-2 quantile boundary shifts on discrete M5 unit counts (`y = 1`) move hard-gated raw `q10`/`q90` coverage, and `Hybrid + CQR`'s large conformal scale (`Qn = 666.82`) amplifies tiny underlying quantile shifts in `SPL`/`CRPS`. Code inspection confirms neither `train_stage2`, `coupled_output_*`, nor Stage-1 training changed between `d045cb8` and `rev7`.
  - As expected, `MIS` differs across all models because `rev7` uses `alpha_m = 0.20` (matching the 80% interval target) rather than `0.10`.

### Check 6 — Completeness & Missing Values
- All **`45`** `results/rev7/predictions/{dataset}_o{origin}_s{seed}.csv.gz` files exist (`15` UCI × `18,000` rows, `15` Car Parts × `6,276` rows, `15` M5 × `45,000` rows; `71` columns each), paired with all **`45`** `results/rev7/run_meta/{dataset}_o{origin}_s{seed}.json` files.
- Missing value check across all `45` prediction files: **`0` NaNs**.

---

## Section 5 Cross-Check & Key Findings
- **UCI & Car Parts vs Section 5 Reference:** All `10` calendar-order rows (`5` UCI, `5` Car Parts) match the Section 5 expected `SPL`, `Cov(all)`, `Cov(occ)`, and `Cov(tail)` values to **`0.000` at 3 decimals**.
- **Calendar-Order Effect (`rev7`):**
  - On **UCI** (`90` test dates), eliminating look-ahead removes `Hybrid + ACI` instability completely (`SPL = 167.160 -> 0.480 ± 0.182`), drops `Soft + ACI` `Cov(all)` from `0.801 ± 0.000` to `0.739 ± 0.004`, and reduces `Additive ACI (positive days)` `Cov(occ)` from `0.800 ± 0.000` to `0.737 ± 0.010` (`Hybrid`, `final Q = 68.0471 ± 5.3734`, `final αₜ = 0.1221 ± 0.0066`) and `0.749 ± 0.011` (`Soft`, `final Q = 55.3218 ± 3.1682`, `final αₜ = 0.1370 ± 0.0095`). Larger `gamma` (`0.05 -> 0.773`, `0.10 -> 0.787`) partially closes the adaptation lag over 90 days.
  - On **Car Parts** (`6` monthly dates), taking only `6` `alpha_t` steps limits normalized `Soft + ACI` (`Cov(all) = 0.637 ± 0.095`, `Cov(occ) = 0.600 ± 0.033`), whereas `Additive ACI (positive days)` stays well-calibrated (`Cov(occ) = 0.871 ± 0.042` Hybrid with `final Q = 0.2298 ± 0.3488`, `0.803 ± 0.016` Soft with `final Q = 0.0641 ± 0.0625`). `Hybrid + ACI` inherits `Hybrid + CQR`'s `min_width`-amplified `Qn` (`SPL = 26.572 ± 8.844`) regardless of update order.
  - On **M5** (`500` series, `90` test dates), calendar-order `Soft + ACI` reaches `Cov(all) = 0.795 ± 0.002` (`SPL = 0.336 ± 0.011`) and improves `Cov(occ)` (`0.736 ± 0.017` vs `0.714 ± 0.012` series order) and `Cov(tail)` (`0.842 ± 0.015` vs `0.763 ± 0.025`). Static M5 controls reported here for the first time show `Soft + Mondrian CQR` (`SPL = 0.315 ± 0.010`, `Cov(all) = 0.786 ± 0.002`, `Cov(occ) = 0.661 ± 0.017`) and `Soft + Pooled additive CQR (positive days)` (`SPL = 0.315 ± 0.010`, `Cov(all) = 0.919 ± 0.008`, `Cov(occ) = 0.804 ± 0.002`); because M5 `Pooled additive CQR (positive days)` already covers `>= 0.80` on positive days (`0.905` Hybrid, `0.804` Soft), calendar-order `Additive ACI (positive days)` keeps `final Q = 0.0000 ± 0.0000` (`final αₜ = 0.3882 ± 0.0139` Hybrid, `0.2084 ± 0.0033` Soft) and matches the static pooled additive results (`Cov(occ) = 0.905 ± 0.008` Hybrid, `0.804 ± 0.002` Soft).

## Deliverables Created / Updated
- `results/rev7/{uci,carparts,m5}_{results,dm_tests,timing_runs}.csv`
- `results/rev7/predictions/*.csv.gz` (`45` files) and `results/rev7/run_meta/*.json` (`45` files)
- `results/rev7/sample_forecast_16014.csv`
- `results/rev7/TABLE_CALENDAR_ACI.md`
- `results/rev7/CHANGELOG_rev7.md`
- `figures/fig6_timeseries_forecast_rev3.png` and `figures/fig6_timeseries_forecast_rev3.pdf`

## Block bootstrap (Section 6.1)
- code/block_bootstrap_rev7.py recomputes the Section 6.1 block bootstrap on the
  calendar-order (rev7) predictions: 5,000 draws resampling series, seeds and
  calendar blocks (14 days on UCI and M5, 2 months on Car Parts; empty blocks
  dropped), seed 0. M5 is included for the first time.
- Output: results/rev7/block_bootstrap_rev7.csv. Earlier bootstrap files used the
  series-order ACI predictions and are superseded.
