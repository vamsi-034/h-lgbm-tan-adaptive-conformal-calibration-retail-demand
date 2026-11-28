# Revision 6 Changelog (`rev6` — Additive ACI Updated on Positive-Demand Days)

## Scope & Code Change
- Added `additive_aci_positive(...)` right after `aggregated_aci(...)` in `code/H_LGBM_TAN_v4.py`.
- Invoked `additive_aci_positive` inside `run_single_split` on both **Hybrid** and **Soft** `Pooled additive CQR (positive days)` intervals (`alpha = 0.20`, `gamma = 0.02`, `warmup = 5`), applying `Q` to all test rows while appending scores and updating `alpha_t` only on positive-demand rows (`y > 0`).
- Saved 6 new prediction columns (`q{10,50,90}_{hybrid,soft}_addaci_pos`) in all 30 per-row prediction files, added `{hybrid,soft}_addaci_pos_{final_Q,final_alpha_t,n_updates}` to all 30 `run_meta` JSON files, and added `H-LGBM-TAN Hybrid + Additive ACI (positive days)`, `H-LGBM-TAN Soft + Additive ACI (positive days)`, `final_alpha_t`, and `n_updates` to summary aggregation.
- Re-ran the exact default 3-origin × 5-seed (`42–46`) protocol on **UCI** (`3264.8s`) and **Car Parts** (`1244.7s`) into `results/rev6/`.

---

## Step 3 Checks

### Check 1 — Existing Rows Unchanged (`rev6` vs `rev5`)
- **All 30 per-row prediction files (`15` UCI + `15` Car Parts):** max absolute difference across all shared numeric columns = **`0.0`**.
- **Summary CSVs across all 28 existing rows:**
  - Every deterministic column (`MASE (mean)`, `MASE (std)`, `RMSSE`, `SPL`, `CRPS`, `MIS`, `MIS_a010`, `SPEC`, `Cov(all)`, `Cov(occ)`, `Cov(tail)`, `Shortfall(tail)`, `n_tail`, `Qn`, `Qn_g0`, `Qn_g1`, `val_missed_frac`, `test_missed_frac`) has max diff = **`0.000000000`** on both UCI and Car Parts (`val_occ_cov_raw` is `NaN` in both).
  - Only the unseeded `scipy.stats.bootstrap(..., n_resamples=2000)` 95% summary CI bounds on `MASE` differ between runs:
    - **UCI:** `MASE (ci_low)` max diff = `0.003161` at `H-LGBM-TAN + CQR` (`rev6 = 0.899724` vs `rev5 = 0.902886`); `MASE (ci_high)` max diff = `0.006132` at `TSB` (`rev6 = 1.431353` vs `rev5 = 1.425220`), even though underlying `MASE` values match to `0.000000`.
    - **Car Parts:** `MASE (ci_low)` max diff = `0.002634` at `H-LGBM-TAN Hybrid + CQR` (`rev6 = 0.569613` vs `rev5 = 0.566979`); `MASE (ci_high)` max diff = `0.002580` at `H-LGBM-TAN (hybrid)` (`rev6 = 0.613909` vs `rev5 = 0.616489`).

### Check 2 — Update Count (`n_updates == (y > 0).sum()`)
- Verified across **all 30 runs** (`15` UCI + `15` Car Parts): `0` mismatches (`n_updates == (y > 0).sum()` on both Hybrid and Soft in every run).
- Representative single runs (`o0_s42`):
  - **UCI (`uci_o0_s42.csv.gz`):** `(y > 0).sum() = 6405`, `hybrid_addaci_pos_n_updates = 6405`, `soft_addaci_pos_n_updates = 6405`.
  - **Car Parts (`carparts_o0_s42.csv.gz`):** `(y > 0).sum() = 2157`, `hybrid_addaci_pos_n_updates = 2157`, `soft_addaci_pos_n_updates = 2157`.
- Average updates across 15 runs (`mean ± ddof = 0 sd`): UCI `7334.67 ± 771.89`; Car Parts `1909.67 ± 220.27`.

### Check 3 — Recomputed `Cov(occ)` Matches CSV
- Single-run recomputations (`o0_s42`):
  - `uci_o0_s42`: Hybrid `Cov(occ) = 0.799688`, Soft `Cov(occ) = 0.799688`.
  - `carparts_o0_s42`: Hybrid `Cov(occ) = 0.807603`, Soft `Cov(occ) = 0.796940`.
- 15-run recomputed mean ± `ddof = 0` sd vs `results/rev6/{uci,carparts}_results.csv` (exact match, `diff = 0.000000000000`):
  - **UCI Hybrid + Additive ACI (pos):** `0.799677330 ± 0.000077922` (CSV: `0.799677330 ± 0.000077922`)
  - **UCI Soft + Additive ACI (pos):** `0.799581100 ± 0.000105417` (CSV: `0.799581100 ± 0.000105417`)
  - **Car Parts Hybrid + Additive ACI (pos):** `0.837271718 ± 0.050499559` (CSV: `0.837271718 ± 0.050499559`)
  - **Car Parts Soft + Additive ACI (pos):** `0.800042388 ± 0.003785315` (CSV: `0.800042388 ± 0.003785315`)

### Check 4 — Column Completeness & Missing Values
- All `30` `results/rev6/predictions/*.csv.gz` files (`15` UCI × `18,000` rows; `15` Car Parts × `6,276` rows) contain all `6` new columns (`q{10,50,90}_{hybrid,soft}_addaci_pos`), with **`0` NaNs** across the new columns and across all `65` columns.

### Check 5 — Final `alpha_t` and `final Q` (`mean ± ddof = 0 sd`, 15 runs)
- **UCI:**
  - `Hybrid + Additive ACI (positive days)`: `final_Q = 44.305962 ± 4.120163`, `final_alpha_t = 0.184667 ± 0.016111`
  - `Soft + Additive ACI (positive days)`: `final_Q = 40.016542 ± 2.351118`, `final_alpha_t = 0.178000 ± 0.011776`
- **Car Parts:**
  - `Hybrid + Additive ACI (positive days)`: `final_Q = 0.000000 ± 0.000000`, `final_alpha_t = 0.596667 ± 0.307296`
  - `Soft + Additive ACI (positive days)`: `final_Q = 0.401572 ± 0.444274`, `final_alpha_t = 0.207333 ± 0.144133`

### Section 5 Cross-Check Against Expected Reference Values
- All 4 configurations (`UCI` and `Car Parts` × `Hybrid` and `Soft`) match Section 5 expected `SPL`, `Cov(all)`, `Cov(occ)`, and `Cov(tail)` values to **`0.000` at 3 decimals** (`max_raw_diff <= 0.000500`).
