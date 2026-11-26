# Revision 4 Changelog — DeepAR and TFT on M5 and Car Parts (Reviewer 1, Comment 6)

## Step 1 — Extended Scripts (`code/rev4_gluonts_utils.py`, `code/deepar_baseline.py`, `code/tft_baseline.py`)

- Added shared helper module `code/rev4_gluonts_utils.py` and extended `--dataset` choices in `code/deepar_baseline.py` and `code/tft_baseline.py` to `["synthetic", "uci", "m5", "carparts"]`.
- Matched main pipeline (`H_LGBM_TAN_v4.run_full_experiment`) loading, feature engineering (`"daily"` for UCI/M5/synthetic, `"monthly"` for Car Parts Snyder 1,046 via `data/carparts_snyder1046.csv` with `min_zero_frac=None`), and rolling-origin splitting (`n_origins=3`, `min_train_frac=0.60`, horizon `90` for daily, `6` for monthly):
  - Daily GluonTS setup: `freq="D"`, `prediction_length=90`, `context_length=90`, dynamic real features `["lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28", "day_of_week_sin", "day_of_week_cos"]`.
  - Monthly Car Parts GluonTS setup: `freq="M"` for `PandasDataset`/estimator (required because Pandas 2.x `to_period` rejects `"MS"`) paired with `pd.date_range(..., freq="MS")` so forecast timestamps align 1-to-1 with month-start test dates (`2000-12-01..2001-05-01`, etc.), `prediction_length=6`, `context_length=6`, dynamic real features `["lag_1", "lag_3", "lag_6", "lag_12", "roll_mean_3", "roll_mean_6", "month_of_year_sin", "month_of_year_cos"]`.
- Preserved all model hyperparameters (`DeepAR`: 2 layers, `hidden_size=40`, `NegativeBinomialOutput()`, `lr=3e-4`, `gradient_clip_val=1.0`, `epochs=100`; `TFT`: `hidden_dim=40`, `lr=1e-3`, `quantiles=[0.1, 0.5, 0.9]`, `epochs=50`, `num_samples=100`).
- Enabled GPU execution (`NVIDIA GeForce GTX 1650`) for TFT (`--accelerator auto` -> `gpu`) after verifying faster training than CPU (`290.5s` GPU vs `487.2s` CPU on UCI `o0 s42`) with equivalent behavior.
- Added strict `(series_id, date)` alignment assertions (0 missing keys, evaluated row count == `len(test_df)`), `FiniteLossMonitor` training callback + prediction/metric finiteness flags, `MIS` ($\alpha_m = 0.20$) + `MIS_a010` ($\alpha_m = 0.10$), `tail_metrics` (`Cov(tail)`, `Shortfall(tail)`, `n_tail`), per-row forecast exports (`results/rev4/predictions_{deepar,tft}/{dataset}_o{origin}_s{seed}.csv.gz`), incremental CSV checkpointing, and single-retry divergence handling.

## Step 2 — Single-Split Checks (`origin=0, seed=42`, GPU) & Runtime Estimates

All single-split checks completed with `exit=0`, `finite_ok=True`, and exact `test_df` row counts (`results/rev4/step2_checks/` and `results/rev4/log_step2_checks.txt`):

1. **UCI DeepAR Sanity Check (`o0, s42`, `n_test=18000`):**
   - `rev4`: `MASE=1.0217`, `RMSSE=0.7431`, `SPL=0.4673`, `CRPS=25.218`, `MIS_a010=452.35`, `MIS=240.43`, `Cov(all)=0.8449`, `Cov(occ)=0.5642`, `train=257.3s`, `infer=4.9s`.
   - Prior `results/deepar_uci_results.csv` (`o0, s42`): `MASE=1.0222`, `RMSSE=0.7431`, `SPL=0.4718`, `CRPS=25.462`, `MIS_a010=451.64`, `Cov(all)=0.8546`, `Cov(occ)=0.5914`. Matches cleanly within seed variation.
2. **UCI TFT GPU vs. CPU (`o0, s42`, `n_test=18000`):**
   - `rev4` GPU: `MASE=1.0318`, `RMSSE=0.7426`, `SPL=0.4730`, `CRPS=25.524`, `Cov(all)=0.4672`, `Cov(occ)=0.5571`, `train=290.5s`, `infer=1.0s` (vs. `train=487.2s` CPU in `results/tft_uci_results.csv`; `1.68×` faster on GPU, with `Cov(all)` within normal UCI TFT seed range `0.310..0.808`).
3. **Car Parts DeepAR (`o0, s42`, `n_test=6276` = `run_meta/carparts_o0_s42.json`):**
   - `MASE=6004.3177`, `SPL=2188.3072`, `Cov(all)=0.9197`, `Cov(occ)=0.7687`, `finite_ok=True`, `train=91.2s`, `infer=2.9s`.
   - Diagnostic inspection (`s42` and `s43`): `train_loss` converges normally (`1.019` / `1.025`), and 99.9% of rows stay bounded (`q50 <= 4`), but 2–3 low-demand series (`T2312`, `T1980`, `T1707`) suffer compounding positive autoregressive rollout feedback under `NegativeBinomialOutput` (e.g., `T2312` `q90`: `3 -> 5 -> 16 -> 451 -> 9.0e5 -> 2.16e8`). Hyperparameters remain untouched per protocol.
4. **M5 DeepAR (`o0, s42`, `n_test=45000`):**
   - `MASE=243797.0542`, `SPL=116348.7486`, `Cov(all)=0.9330`, `Cov(occ)=0.8182`, `finite_ok=True`, `train=145.0s`, `infer=12.3s` (similar `NegativeBinomialOutput` autoregressive tail explosion).
5. **Car Parts TFT GPU (`o0, s42`, `n_test=6276`):**
   - `MASE=0.5736`, `RMSSE=0.7196`, `SPL=0.2043`, `CRPS=0.417`, `MIS=3.33`, `Cov(all)=0.8209`, `Cov(occ)=0.4970`, `Cov(tail)=0.0647`, `finite_ok=True`, `train=240.9s`, `infer=4.1s`.
6. **M5 TFT GPU (`o0, s42`, `n_test=45000`):**
   - `MASE=1.0758`, `RMSSE=0.9977`, `SPL=0.3536`, `CRPS=0.574`, `MIS=4.24`, `Cov(all)=0.8496`, `Cov(occ)=0.7227`, `Cov(tail)=0.6049`, `finite_ok=True`, `train=291.9s`, `infer=3.0s`.

### Estimated Step 3 & Step 4 Wall-Clock Time (GPU: NVIDIA GeForce GTX 1650)

- **DeepAR — M5 (`15` runs):** `~157s × 15 + 15s load ≈ 40 min`
- **DeepAR — Car Parts (`15` runs):** `~94s × 15 ≈ 24 min`
- **TFT — Car Parts (`15` runs, GPU):** `~245s × 15 ≈ 61 min`
- **TFT — M5 (`15` runs, GPU):** `~295s × 15 + 15s load ≈ 75 min`
- **Step 3 total:** **~3.3 hours** (`~200 min`)
- **Step 4 optional UCI re-runs (GPU):** DeepAR `~65 min` (`~262s × 15`) + TFT `~73 min` (`~292s × 15`) ≈ **~2.3 hours**

## Step 3 (DeepAR Completed — M5 & Car Parts, GPU)

- **DeepAR — M5 (`results/rev4/deepar_m5_results.csv`, 15 runs, `100.3–107.9s` train, `6.1–6.5s` infer per run):**
  - `MASE = 377567.555 ± 670434.448` (`median = 154404.403`, `min = 1.039`), `SPL = 161593.472 ± 266573.359` (`median = 63935.222`, `min = 1.115`), `CRPS = 265992.01 ± 434066.04`, `MIS = 2433922.07 ± 4050137.57`, `Cov(all) = 0.919 ± 0.008`, `Cov(occ) = 0.797 ± 0.014`, `Cov(tail) = 0.540 ± 0.044`, `finite_ok = True` (all 15 runs).
  - Divergence retry: `o0 s43` (`SPL = 1065881.32 > 10 × median 63935.22`) was re-run once with `seed=43` and reproduced identically (`retried_divergence=True`), so it was retained and flagged. Across all 15 splits, `2..12` series per split (`median = 5 / 500`, ~1.0%) experienced autoregressive `NegativeBinomialOutput` sample explosion (`max q90` up to `4.3e9`).
- **DeepAR — Car Parts (`results/rev4/deepar_carparts_results.csv`, 15 runs, `67.2–69.0s` train, `2.4–2.5s` infer per run):**
  - `MASE = 2243612.332 ± 3322849.376` (`median = 601042.866`, `min = 12.508`), `SPL = 907659.769 ± 1352577.199` (`median = 224005.437`, `min = 7.350`), `CRPS = 1770822.82 ± 2649583.30`, `MIS = 15620202.69 ± 23470694.63`, `Cov(all) = 0.928 ± 0.014`, `Cov(occ) = 0.777 ± 0.023`, `Cov(tail) = 0.026 ± 0.014`, `finite_ok = True` (all 15 runs).
  - Divergence retries: `o1 s44` (`SPL = 3093658.38`) and `o1 s46` (`SPL = 4875334.90`, both `> 10 × median 224005.44`) were each re-run once with their same seed and reproduced identically, so both were retained and flagged. Across all 15 splits, `1..21` series per split (`median = 3 / 1046`, ~0.3%) suffered autoregressive runaway (`max q90` up to `4.3e9`), while 99.7% of series remained well-behaved (`Cov(all) = 0.928`, `Shortfall(tail) ~ 3.0`).

## Step 3 (TFT Completed — M5 & Car Parts, GPU)

- **TFT — M5 (`results/rev4/tft_m5_results.csv`, 15 runs, `104.8–116.2s` train, `1.0–1.3s` infer per run, zero divergence retries):**
  - `MASE = 1.051 ± 0.043`, `RMSSE = 0.938 ± 0.047`, `SPL = 0.349 ± 0.014`, `CRPS = 0.584 ± 0.030`, `MIS = 4.362 ± 0.234`, `MIS_a010 = 6.103 ± 0.464`, `Cov(all) = 0.811 ± 0.082`, `Cov(occ) = 0.701 ± 0.026`, `Cov(tail) = 0.527 ± 0.066`, `Shortfall(tail) = 2.932 ± 0.291`, `finite_ok = True` (all 15 runs).
- **TFT — Car Parts (`results/rev4/tft_carparts_results.csv`, 15 runs, `81.2–91.1s` train, `1.3–1.9s` infer per run, zero divergence retries):**
  - `MASE = 0.519 ± 0.056`, `RMSSE = 0.670 ± 0.038`, `SPL = 0.189 ± 0.016`, `CRPS = 0.372 ± 0.041`, `MIS = 3.018 ± 0.271`, `MIS_a010 = 4.435 ± 0.473`, `Cov(all) = 0.749 ± 0.099`, `Cov(occ) = 0.558 ± 0.072`, `Cov(tail) = 0.136 ± 0.059`, `Shortfall(tail) = 2.507 ± 0.099`, `finite_ok = True` (all 15 runs).

  (Precise 3-decimal `Cov(occ)` on TFT M5 is `0.700 ± 0.026`.)

## Step 4 — UCI MIS ($\alpha_m = 0.20$) Re-runs (`results/rev4/{deepar,tft}_uci_results.csv`, GPU)

- **DeepAR — UCI (`15` runs, `163.5 ± 68.3s` train, `4.4 ± 2.1s` infer, zero retries, `all finite`):**
  - `MASE = 0.958 ± 0.081`, `SPL = 0.426 ± 0.040`, `CRPS = 24.80 ± 1.49`, **`MIS (αₘ=0.20) = 232.32 ± 14.25`**, `MIS_a010 = 435.53 ± 30.55`, `Cov(all) = 0.810 ± 0.042`, `Cov(occ) = 0.539 ± 0.072`. Matches `results/deepar_uci_results.csv` (`MASE = 0.959`, `SPL = 0.431`, `MIS_a010 = 438.46`, `Cov(all) = 0.829`).
- **TFT — UCI (`15` runs, GPU, `102.5 ± 4.8s` train, `0.36 ± 0.02s` infer, zero retries, `all finite`):**
  - `MASE = 0.965 ± 0.082`, `SPL = 0.430 ± 0.041`, `CRPS = 25.03 ± 1.38`, **`MIS (αₘ=0.20) = 234.76 ± 13.22`**, `MIS_a010 = 440.74 ± 28.81`, `Cov(all) = 0.623 ± 0.125`, `Cov(occ) = 0.546 ± 0.039`. Matches `results/tft_uci_results.csv` (`MASE = 0.974`, `SPL = 0.418`, `MIS_a010 = 446.26`, `Cov(all) = 0.630`) within seed noise.

## Step 5 — Final Report Generation (`code/rev4_build_reports.py`)

- Built `results/rev4/TABLES_DEEPAR_TFT.md` (Tables 6, 7, 8, upper-tail coverage/shortfall, GPU runtime summary, and Table 3 UCI `MIS` at $\alpha_m = 0.20$ with `ddof = 0`).
- Built `results/rev4/FINDINGS_rev4.md` (under half a page) summarizing benchmark rankings across M5, Car Parts, and UCI plus the DeepAR Negative Binomial autoregressive rollout divergence diagnostic.
- Verified `results/v1_submission/`, `results/rev2/`, `results/rev3/`, and all `.docx` files remain untouched.
