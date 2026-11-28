# Revision 5 Changelog (`rev5` — Pooled Additive CQR Controls, Reviewer 1 Comment 4)

## Scope & Code Change
- Modified `code/H_LGBM_TAN_v4.py` (`run_single_split` and `model_names` in `run_full_experiment`) to add two single-group (`g = 0` for all rows) additive CQR controls on both **Hybrid** and **Soft** backbones using `mondrian_cqr` and `apply_mondrian`:
  - `H-LGBM-TAN {Hybrid,Soft} + Pooled additive CQR (all days)` — calibrated on all validation days
  - `H-LGBM-TAN {Hybrid,Soft} + Pooled additive CQR (positive days)` — calibrated on positive-demand validation days (`cal_occ_mask`)
- Saved 12 new forecast columns (`q{10,50,90}_{hybrid,soft}_pooladd_{all,pos}`) in all 30 per-row prediction files and 4 shifts (`Qn_{hybrid,soft}_pooladd_{all,pos}`) in all 30 `run_meta` JSON files.
- Re-ran the exact default 3-origin × 5-seed (`42–46`) protocol on **Car Parts** (`data/carparts_snyder1046.csv`, `2999.4s`) and **UCI** (`data/uci_online_retail_processed.csv`, `2946.9s`) into `results/rev5/`.

---

## Step 3 Verification Checks

### Check 1 — Existing Rows Unchanged (`rev5` vs `rev2` / `rev3`)

- **Per-row prediction parity across all 30 runs:**
  - Car Parts (`15` runs vs `results/rev3/predictions/`): max absolute difference across all shared numeric columns = **`0.0`**.
  - UCI (`15` runs vs `results/rev2/predictions/`): max absolute difference across all shared numeric columns = **`0.0`**.
- **Summary CSV comparison (all 24 existing model rows):**
  - **Car Parts (`rev5/carparts_results.csv` vs `rev3/carparts_results.csv`):**
    - Every deterministic metric (`MASE (mean)`, `MASE (std)`, `RMSSE`, `SPL`, `CRPS`, `MIS`, `MIS_a010`, `SPEC`, `Cov(all)`, `Cov(occ)`, `Cov(tail)`, `Shortfall(tail)`, `n_tail`, `Qn`, `Qn_g0`, `Qn_g1`, `val_missed_frac`, `test_missed_frac`) has max diff = **`0.000000000`**.
    - Only the summary `scipy.stats.bootstrap(..., n_resamples=2000)` 95% CI bounds (called without a fixed `random_state` at line 1869) vary slightly:
      - `MASE (ci_low)`: max diff = `0.002011828` (at `Croston`)
      - `MASE (ci_high)`: max diff = `0.003063758` (at `Hurdle-only`)
  - **UCI (`rev5/uci_results.csv` vs `rev2/uci_results.csv`):**
    - Every deterministic metric listed above has max diff = **`0.000000000`** (`val_occ_cov_raw` is `NaN` in both). Even GPU training reproduced bit-for-bit identically (`0.000000` prediction diff).
    - Only the unseeded `scipy.stats.bootstrap` summary CI bounds vary slightly:
      - `MASE (ci_low)`: max diff = `0.004981747` (at `TSB`: `rev5 = 1.253443` vs `rev2 = 1.248461`)
      - `MASE (ci_high)`: max diff = `0.003470758` (at `H-LGBM-TAN + ACI`: `rev5 = 0.978815` vs `rev2 = 0.975345`)

### Check 2 — Sanity of New Pooled Additive CQR Rows

1. **`Pooled additive CQR (all days)` single `Qn` shift per run (`mean ± population sd`, `ddof = 0`, 15 runs):**
   - **Car Parts (`Hybrid`):** `0.997821 ± 0.003888` (`min = 0.988006`, `max = 1.000000`)
   - **Car Parts (`Soft`):** `0.490573 ± 0.016775` (`min = 0.469682`, `max = 0.524659`)
   - **UCI (`Hybrid`):** `1.460918 ± 0.207022` (`min = 1.213356`, `max = 1.862614`)
   - **UCI (`Soft`):** `0.785835 ± 0.101452` (`min = 0.633313`, `max = 0.998595`)
2. **Absence of normalized-score `1000` / `2000` artifacts:**
   - Verified across all 4 pooled additive variants × 15 runs per dataset (`120` shift values total): **0 occurrences** of `1000.0` or `2000.0`.
   - `Pooled additive CQR (positive days)` ranges:
     - Car Parts `Hybrid`: `1.470978 ± 0.458796` (`[1.000000, 2.000000]`)
     - Car Parts `Soft`: `0.996190 ± 0.055944` (`[0.876902, 1.080563]`)
     - UCI `Hybrid`: `1.428285 ± 0.572489` (`[1.000000, 3.000000]`)
     - UCI `Soft`: `5.735723 ± 3.434379` (`[0.616727, 11.370552]`)
3. **`Cov(all)` for `all days` variants across all 15 runs:**
   - **Car Parts:**
     - `Hybrid + Pooled additive CQR (all days)`: `0.8574 ± 0.0614` (per-run range `0.7164` at `o0_s46` to `0.9320` at `o2_s43`; discrete integer demand mass at `0` and `1` with `Qn ≈ 1.0` elevates average coverage above `0.80`).
     - `Soft + Pooled additive CQR (all days)`: `0.8359 ± 0.0181` (per-run range `0.8171` to `0.8625`).
   - **UCI:**
     - `Hybrid + Pooled additive CQR (all days)`: `0.6970 ± 0.0213` (per-run range `0.6724` at `o1_s45` to `0.7286` at `o0_s46`).
     - `Soft + Pooled additive CQR (all days)`: `0.7004 ± 0.0225` (per-run range `0.6781` at `o2_s43` to `0.7327` at `o0_s43`).
     - *Explanation:* On UCI, static split-conformal calibration on all Q3 validation days mirrors `Mondrian CQR` (`Hybrid = 0.7308 ± 0.0430`, `Soft = 0.6955 ± 0.0369`) rather than `0.80` on test because of seasonal distribution shift into the Q4 peak window (`o0` positive-demand rate rises from `1731 / 6400 = 27.0%` in validation to `40.7% ± 4.3%` across test splits, with `val_missed_frac = 0.126` vs `test_missed_frac = 0.381` on `o0_s42`). Adaptive online calibration (`+ ACI`) re-anchors `Cov(all)` to `0.8006 ± 0.0003`.

### Check 3 — Per-Row File Counts, Columns, and NaNs

- `results/rev5/predictions/`: `30` `.csv.gz` files (`15` Car Parts + `15` UCI).
  - Every Car Parts file: **`6,276` rows** (`n_test`), all `12` new `pooladd` columns present, **`0` NaNs** (both across the `12` new columns and across all `59` columns).
  - Every UCI file: **`18,000` rows** (`n_test`), all `12` new `pooladd` columns present, **`0` NaNs** across all `59` columns.
- `results/rev5/run_meta/`: `30` `.json` files (`15` Car Parts + `15` UCI), each containing `Qn_hybrid_pooladd_all`, `Qn_hybrid_pooladd_pos`, `Qn_soft_pooladd_all`, and `Qn_soft_pooladd_pos`.
