# Revision 4 Findings — DeepAR & TFT on M5, Car Parts, and UCI

## 1. Benchmark Rankings (MASE and SPL Means)

- **M5 (`v1` / `rev3` / `rev4`):**
  - MASE: 1. H-LGBM-TAN (mixture/soft) (`0.944`), 2. Hurdle-only (`0.954`), 3. TSB-empirical mix (`1.030`), 4. TFT (`1.051`), 5. DeepAR (`377567.555`)
  - SPL: 1. H-LGBM-TAN (mixture) (`0.299`), 2. Soft + ACI (`0.324`), 3. TSB-empirical mix (`0.338`), 4. TFT (`0.349`), 5. DeepAR (`161593.471`)
- **Car Parts (`rev3` Snyder 1,046 / `rev4`):**
  - MASE: 1. TFT (`0.519`), 2. Hurdle-only (`0.582`), 3. H-LGBM-TAN (mixture/soft) (`0.594`), 4. TSB-empirical mix (`0.701`), 5. DeepAR (`2243612.332`) (TFT also has higher `RMSSE = 0.670` vs. `0.623` for Soft/Hybrid).
  - SPL: 1. H-LGBM-TAN (mixture) (`0.183`), 2. TFT (`0.189`), 3. TSB-empirical mix (`0.193`), 4. Soft + ACI (`0.205`), 5. DeepAR (`907659.769`); TFT under-covers (`Cov(all) = 0.749`, `Cov(occ) = 0.558`) vs. `H-LGBM-TAN (mixture)` (`0.935`, `0.785`).
- **UCI (`rev2` / `rev3` / `rev4` Step 4):**
  - MASE: 1. H-LGBM-TAN (soft/hybrid) (`0.943`), 2. DeepAR (`0.958`), 3. TFT (`0.965`), 4. Hurdle-only (`0.977`), 5. TSB-empirical mix (`1.329`)
  - SPL: 1. Soft + ACI (`0.416`), 2. TSB-empirical mix (`0.419`), 3. DeepAR (`0.426`), 4. TFT (`0.430`), 5. H-LGBM-TAN (mixture) (`0.430`); new `MIS (αₘ=0.20)` = `232.32 ± 14.25` (DeepAR), `234.76 ± 13.22` (TFT), vs. `239.65 ± 5.53` (`H-LGBM-TAN mixture`) and `226.77 ± 8.50` (`Soft + ACI`).

## 2. Divergence, Alignment & Parity Notes

- **Alignment & Finiteness:** `100%` exact `(series_id, date)` test-row alignment (`n_test = 45,000` M5, `6,276` Car Parts, `18,000` UCI) and `finite_ok = True` (zero non-finite training losses or forecasts) across all `90` runs (`6 × 15`).
- **DeepAR `NegativeBinomialOutput` Autoregressive Divergence (M5 & Car Parts):** `train_loss` converged normally and `Cov(all)` (`0.919` M5; `0.928` Car Parts) plus `Shortfall(tail)` (`3.331` M5; `3.048` Car Parts) remained bounded, yet `2–12/500` series per M5 split (`median 5`) and `1–21/1,046` series per Car Parts split (`median 3`) exploded up to `q90 = 4.3e9` during autoregressive count feedback. Single-retry runs (`M5 o0 s43`; `Car Parts o1 s44, o1 s46`) reproduced identically. Split medians remain extreme (`M5`: `MASE = 154,404.4`, `SPL = 63,935.2`; `Car Parts`: `MASE = 601,042.9`, `SPL = 224,005.4`).
- **Step 4 UCI Parity:** `rev4` DeepAR matches `results/deepar_uci_results.csv` within seed noise across every metric. `rev4` TFT matches `MASE`, `SPL`, `CRPS`, and `MIS_a010` closely (`SPL = 0.430` vs. `0.418`), while `Cov(all)` (`0.623` vs. `0.630`) reflects the known zero-boundary quantile sensitivity observed in the original UCI TFT runs (`0.310–0.808`).
