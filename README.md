# H-LGBM-TAN: Hybrid LightGBM–Temporal Attention Network with Adaptive Conformal Calibration for Intermittent Retail Demand Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch](https://img.shields.io/badge/framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Model: LightGBM](https://img.shields.io/badge/model-LightGBM-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end framework combining **two-stage hurdle LightGBM classification**, **Bidirectional GRU Temporal Attention Network (BiGRU-TAN)** sequence regression, and **Conformal Calibration (Mixture / CQR / Calendar-Order & Additive ACI)** for probabilistic forecasting of sparse, zero-inflated, and lumpy retail demand.

---

## 📖 Topic Overview: The Intermittent Retail Demand Problem

Retail supply chains frequently encounter products characterized by **intermittent and lumpy demand**—inventory items (e.g., replacement automotive parts, slow-moving electronics, industrial hardware, or wholesale retail items) where demand arrives sporadically and sales volume is zero on the majority of days.

```
Demand Volume
  ▲
  │                                   ▲ (4,000 unit spike)
  │                                   │
  │            ▲ (500 unit spike)     │
  │            │                      │
  │───0──0──0──┼──0──0──0──0──0──0──0──┼──0──0──0──0──► Time (Days)
     (70%+ Zero-Demand Periods)
```

According to the classic **Syntetos–Boylan classification grid**, demand is categorized by two fundamental properties:
1. **Average Demand Interval ($p$)**: The average number of periods between successive non-zero transactions ($p \ge 1.32$ denotes intermittent demand).
2. **Squared Coefficient of Variation ($CV^2$)**: The volatility of transaction quantities ($CV^2 \ge 0.49$ denotes lumpy demand).

When a time series exhibits both $p \ge 1.32$ and high $CV^2$ (in our UCI retail benchmark, $CV^2 = 35.8$), forecasting becomes an extreme challenge due to two competing statistical characteristics:

* **Extreme Zero-Inflation (Sparsity)**: In our processed UCI retail benchmark, **71.75% of daily observations are exact zeros**. Standard single-stage regression models (linear models, plain neural networks, or standard gradient boosting) minimize continuous squared or absolute loss by collapsing predictions toward the dominant zero mass. This creates systemic under-prediction of genuine sales while generating false continuous micro-demand signals on zero days.
* **Heavy-Tailed Volatility (Lumpiness)**: When transactions occur, order sizes span orders of magnitude—from single-unit purchases to massive institutional bulk orders of 500 to 4,000+ units. Traditional parametric assumptions (Gaussian, Poisson) fail to accommodate these heavy tails.
* **Uncertainty Calibration Failure**: Reliable inventory management requires valid prediction intervals (e.g., nominal 80% coverage) to compute safety stocks. Standard quantile regression often under-covers during active demand surges or explodes when normalized conformal scores divide by near-zero gated interval widths.

---

## 🚀 The H-LGBM-TAN Solution

H-LGBM-TAN decouples the forecasting problem into distinct occurrence, magnitude, and calibration stages:

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: OCCURRENCE GATE & POINT ENSEMBLE (LightGBM / XGBoost)                   │
│  • Binary Classifier: Predicts P(Occurrence) on zero-inflated horizon            │
│  • Optimal Operating Threshold: Youden's J validation tuning (θ*)                │
│  • Point Ensemble: Gradient-boosted point regression baseline                    │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: TEMPORAL SEQUENCE MODELING & QUANTILE HEADS (BiGRU + Attention)         │
│  • Bidirectional GRU: Captures forward and backward temporal dependencies        │
│  • Temporal Attention Network (TAN): Multi-scale weighting across lag horizons    │
│  • Multi-Task Heads: Conditional mean & pinball quantiles (q10, q50, q90)        │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: COUPLING MECHANISMS & CONFORMAL CALIBRATION                             │
│  • Coupling: Hard, Soft, Hybrid, and Hurdle-Mixture quantile inversion           │
│  • Static Calibration: CQR, Mondrian CQR, Pooled Additive CQR                    │
│  • Online Calibration: Calendar-Order ACI / AgACI & Positive-Day Additive ACI    │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Key Methodological Contributions

1. **Youden's $J$ Threshold Optimization**: Rather than applying a naive 0.5 decision cutoff that destroys sensitivity under 70%+ zeros, Stage 1 tunes $\theta^*$ via validation Youden's $J$ ($J = \text{TPR} - \text{FPR}$), yielding $\theta^* = 0.269 \pm 0.033$ ($\text{AUC} = 0.775$) on UCI.
2. **Multi-Head BiGRU-TAN**: Uses sequence history (rolling averages, cyclical calendar encodings, historical demand lags) to predict active demand magnitudes trained cleanly on positive-demand targets.
3. **Hurdle-Mixture Quantiles & Structural Stability**: Inverting the two-part hurdle CDF (`H-LGBM-TAN (mixture)`) naturally produces zero-inflated prediction intervals without dividing by zero widths, avoiding the conformal scale blow-ups observed when normalized CQR/ACI is applied to hard-gated `[0, 0]` intervals (Car Parts `Hybrid + CQR/ACI`: `SPL = 26.572`; M5 `Hybrid + CQR/ACI`: `SPL = 48.001`).
4. **Calendar-Order (No Look-Ahead) ACI & Additive Positive-Day ACI (`rev7`)**: Processing test dates strictly in ascending calendar order (one $\alpha_t$ update step per date after revealing that date's demands) eliminates cross-series future-date look-ahead. Updating unnormalized additive shifts on positive-demand days (`Soft + Additive ACI (positive days)`) stabilizes `SPL` across all benchmarks while lifting occurrence-conditional coverage ($Cov(occ)$).

---

## 📊 Benchmark Datasets & Results Summary

The framework is evaluated across three intermittent benchmarks over `15` rolling-origin runs (`3` origins × `5` seeds `42–46`):

1. **UCI Online Retail II**: 200 intermittent series (74,800 daily rows; `18,000` test rows/split, $N = 270,000$ total test forecasts across 15 runs; 71.75% zero share, $CV^2 = 35.8$).
2. **Automotive Car Parts (Snyder 1,046 subset)**: 1,046 monthly spare-parts series (53,346 rows; `6,276` test rows/split, `1998-01` to `2002-03`) reconstructed via [build_carparts_snyder.py](code/build_carparts_snyder.py) from Monash/Zenodo record `4656022` (`car_parts_dataset_with_missing_values.zip`: 2,674 raw series, 2,509 complete 51-month series, 1,046 retained under Snyder, Ord & Beaumont 2012; 59.05% zero share, $CV^2_+ = 0.561$).
3. **M5 Walmart Competition**: 500 randomly sampled intermittent retail series (`45,000` test rows/split, $N = 675,000$ total test forecasts across 15 runs), including full calendar-order ACI, Mondrian CQR, pooled additive controls, Stage-1 gate diagnostics, TSB-empirical mixture, and `DeepAR`/`TFT` baselines.

### Representative Performance Comparison (`rev7` & `rev4`, `MIS` at $\alpha_m = 0.20$)

#### UCI Online Retail (`N = 18,000` test rows/split)

| Model Family | Model Variant | MASE (Point) ↓ | SPL (80%) ↓ | Cov(all) | Cov(occ) | MIS ($\alpha_m = 0.20$) ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Statistical Baselines** | Croston's Method | 1.309 | — | — | — | — |
| | Syntetos-Boylan (SBA) | 1.298 | — | — | — | — |
| | Teunter-Syntetos-Babai (TSB) | 1.329 | — | — | — | — |
| **Deep Learning Baselines (`rev4`)** | DeepAR | 0.958 | 0.426 | 0.810 | 0.539 | 232.3 |
| | Temporal Fusion Transformer (TFT) | 0.965 | 0.430 | 0.623 | 0.546 | 234.8 |
| **H-LGBM-TAN (`rev7`, Calendar ACI)** | Hard Coupling | 0.977 | 0.440 | 0.633 | 0.398 | 245.4 |
| | Mixture Coupling | **0.943** | 0.430 | 0.774 | 0.452 | 239.7 |
| | Soft + ACI (calendar order) | **0.943** | 0.410 | 0.739 | 0.551 | 221.7 |
| | **Soft + Additive ACI (positive days)** | **0.943** | **0.401** | 0.888 | **0.749** | **213.5** |

#### Car Parts (Snyder 1,046) & M5 (500 Series)

| Dataset | Model Variant | MASE ↓ | SPL (80%) ↓ | Cov(all) | Cov(occ) | MIS ($\alpha_m = 0.20$) ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Car Parts** | TFT (`rev4`) | **0.519** | 0.189 | 0.749 | 0.558 | 3.02 |
| | H-LGBM-TAN (Mixture) | 0.594 | **0.183** | 0.935 | 0.785 | **2.83** |
| | H-LGBM-TAN Soft + ACI (calendar) | 0.594 | 0.219 | 0.637 | 0.600 | 3.17 |
| | H-LGBM-TAN Soft + Additive ACI (pos) | 0.594 | 0.209 | 0.934 | **0.803** | 2.87 |
| | H-LGBM-TAN Hybrid + ACI (calendar) | 0.594 | 26.572 | 0.946 | 0.821 | 784.33 |
| **M5 (500)** | TFT (`rev4`) | 1.051 | 0.349 | 0.811 | 0.700 | 4.36 |
| | H-LGBM-TAN (Mixture) | **0.944** | **0.299** | 0.918 | 0.786 | **3.68** |
| | H-LGBM-TAN Soft + ACI (calendar) | **0.944** | 0.336 | 0.795 | 0.736 | 4.31 |
| | H-LGBM-TAN Soft + Additive ACI (pos) | **0.944** | 0.315 | 0.919 | **0.804** | 3.79 |
| | H-LGBM-TAN Hybrid + ACI (calendar) | **0.944** | 48.001 | 0.923 | 0.888 | 1217.44 |

*(Note: `DeepAR` exhibits occasional autoregressive Negative Binomial tail rollouts on Car Parts and M5—see [results/rev4/FINDINGS_rev4.md](results/rev4/FINDINGS_rev4.md). Full calendar-order vs. series-order ACI and `γ`-sweep tables are in [results/rev7/TABLE_CALENDAR_ACI.md](results/rev7/TABLE_CALENDAR_ACI.md), and Section 6.1 block-bootstrap CIs are in [results/rev7/block_bootstrap_rev7.csv](results/rev7/block_bootstrap_rev7.csv).)*

* **MASE**: Mean Absolute Scaled Error (lower is better; `< 1.0` outperforms naive in-sample persistence).
* **SPL**: Scaled Pinball Loss (probabilistic sharpness).
* **Cov(all)**: Unconditional 80% prediction interval coverage (target = `0.80`).
* **Cov(occ)**: Occurrence-conditional coverage on non-zero demand days.
* **MIS ($\alpha_m = 0.20$)**: Mean Interval Score evaluated at the 80% target (`α = 0.20`; legacy `MIS_a010` at `α = 0.10` is also recorded in result CSVs).

---

## 📁 Repository Structure

```
.
├── code/                                  # Python implementations, benchmarks, and figure generators
│   ├── H_LGBM_TAN_v4.py                   # Core H-LGBM-TAN pipeline (Stage 1–3, CQR/Mondrian/Pooled/Calendar ACI)
│   ├── block_bootstrap_rev7.py            # Section 6.1 paired block bootstrap on rev7 calendar-order predictions
│   ├── deepar_baseline.py                 # DeepAR baseline (synthetic, UCI, Car Parts, M5)
│   ├── tft_baseline.py                    # Temporal Fusion Transformer baseline (UCI, Car Parts, M5)
│   ├── rev4_gluonts_utils.py              # Shared GluonTS data/feature/evaluation helpers (rev4)
│   ├── rev4_build_reports.py              # Generates rev4 DeepAR/TFT tables and findings
│   ├── m5_benchmark.py                    # M5 Walmart benchmark suite
│   ├── m5_run_500.py                      # M5 500-series experiment runner (-> results/rev7)
│   ├── m5_run_1000.py / m5_run_2000.py    # M5 1000/2000-series scalability runners
│   ├── lambda_ablation.py                 # Loss-weight lambda sensitivity experiments
│   ├── mixture_on_lgbm_qr.py              # Mixture coupling ablation without TAN
│   ├── stage1_diagnostics.py              # Stage 1 ROC/PR and pooled confusion-matrix diagnostics
│   ├── qn_diagnostic.py                   # Conformal quantile calibration diagnostics
│   ├── build_carparts_snyder.py           # Builds data/carparts_snyder1046.csv from Monash/Zenodo 4656022
│   ├── convert_carparts.py / download_carparts.py # Legacy Car Parts utilities
│   ├── plot_ts.py                         # Publication 60-day illustrative forecast figure (Stock Code 16014)
│   ├── fig5_coverage.py                   # Figure 5 stratified coverage & Mondrian CQR bars
│   ├── generate_figures.py                # Main figure generation pipeline
│   ├── rev2/                              # Revision 2 bootstrap & report scripts
│   └── rev3/                              # Revision 3 scripts (m5_stage1_missrate, tsb_mixture_baseline, bootstrap_two_way, build_rev3_reports)
├── data/                                  # Clean processed datasets for out-of-the-box execution
│   ├── uci_online_retail_processed.csv    # Processed UCI retail dataset
│   ├── carparts_snyder1046.csv            # Official Snyder (2012) 1,046-series Car Parts subset
│   ├── sample_forecast.csv                # Legacy 60-day rolling test sequence (Stock Code 16014)
│   └── legacy/                            # Archived legacy Car Parts CSV (unused)
├── results/                               # Tabulated results & revision archives
│   ├── v1_submission/                     # Original submission CSV archive
│   ├── rev2/                              # Revision 2 outputs (timing, cluster bootstrap, UCI/CarParts)
│   ├── rev3/                              # Revision 3 outputs (Snyder Car Parts, M5 S1, TSB-mix, 2-way bootstrap)
│   ├── rev4/                              # Revision 4 DeepAR & TFT 15-run outputs across M5, Car Parts, UCI
│   ├── rev5/                              # Revision 5 pooled additive CQR controls (TABLE_POOLED_ADDITIVE.md)
│   ├── rev6/                              # Revision 6 series-order additive ACI on positive days (TABLE_ADDITIVE_ACI.md)
│   ├── rev7/                              # Revision 7 calendar-order ACI (UCI, Car Parts, M5), TABLE_CALENDAR_ACI.md, block_bootstrap_rev7.csv
│   └── *.csv                              # Consolidated/summary CSVs from initial release & ablations
├── figures/                               # Publication-ready figures (300 DPI PNG + vector PDF)
│   ├── fig1_architecture.png              # Figure 1: 3-Stage H-LGBM-TAN Architecture
│   ├── fig2_workflow.png                  # Figure 2: Experimental Methodology Pipeline
│   ├── fig3_stage1_roc_pr.png             # Figure 3: Stage 1 ROC and PR Diagnostic Curves
│   ├── fig4_occurrence_confusion_matrix.png # Figure 4: Pooled Confusion Matrix
│   ├── fig5_data_sparsity.jpg             # Figure 5: Sparsity & Heavy-Tailed Volatility Distribution
│   ├── fig6_m5_scalability.png            # M5 Multi-Scale Benchmark & Log-SPL Stability
│   ├── fig6_timeseries_forecast_rev3.{png,pdf} # 60-day illustrative forecast (rev7 calendar-order Soft + ACI & Mixture)
│   ├── fig7_timeseries_forecast.{png,pdf} # Legacy 60-day illustrative forecast sequence
│   └── supplementary/                     # Auxiliary ablation and bar-chart figures
├── CHANGELOG_rev2.md                      # Revision 2 changelog
├── CHANGELOG_rev3.md                      # Revision 3 changelog
├── CHANGELOG_rev4.md                      # Revision 4 changelog
├── requirements.txt                       # Python dependency specifications
└── README.md                              # Project documentation
```

---

## 🛠️ Quickstart & Execution

### 1. Installation

```bash
git clone https://github.com/vamsi-034/h-lgbm-tan-adaptive-conformal-calibration-retail-demand.git
cd h-lgbm-tan-adaptive-conformal-calibration-retail-demand
pip install -r requirements.txt
```

### 2. Run Main H-LGBM-TAN & Conformal Pipeline (`rev7`, Calendar-Order ACI)

```bash
# Optional: reconstruct official Snyder (2012) 1,046-series Car Parts subset from Zenodo 4656022
python code/build_carparts_snyder.py

# Run full 15-split experiments into results/rev7/
cd code
python H_LGBM_TAN_v4.py --dataset uci --outdir ../results/rev7
python H_LGBM_TAN_v4.py --dataset carparts --outdir ../results/rev7
python m5_run_500.py   # expects raw M5 CSVs under code/m5_data/ (writes -> results/rev7/)

# Ablations & Revision 3 diagnostics
python lambda_ablation.py --dataset carparts
python mixture_on_lgbm_qr.py --dataset carparts
python rev3/m5_stage1_missrate.py
python rev3/tsb_mixture_baseline.py --datasets uci carparts m5
```

### 3. Run DeepAR & TFT Baselines (`rev4`, $\alpha_m = 0.20$)

```bash
python code/deepar_baseline.py --dataset uci --outdir results/rev4
python code/deepar_baseline.py --dataset carparts --outdir results/rev4
python code/deepar_baseline.py --dataset m5 --outdir results/rev4

python code/tft_baseline.py --dataset uci --outdir results/rev4
python code/tft_baseline.py --dataset carparts --outdir results/rev4
python code/tft_baseline.py --dataset m5 --outdir results/rev4

python code/rev4_build_reports.py
```

### 4. Reproduce Figures & Block Bootstrap (`Section 6.1`)

```bash
# Generate architecture and diagnostic plots
python code/generate_figures.py

# Generate two-panel calendar-date illustrative forecast plot (fig6_timeseries_forecast_rev3)
python code/plot_ts.py
```

- Block bootstrap (Section 6.1, rev7): `python code/block_bootstrap_rev7.py  ->  results/rev7/block_bootstrap_rev7.csv`
- Second-round analyses (rev8): `python code/rev8_analyses.py --rev rev8`
- Block bootstrap (rev8): `python code/block_bootstrap_rev8.py`

---

## 📝 Revision History

- **[CHANGELOG_rev2.md](CHANGELOG_rev2.md):** Gate de-aliasing (`C1`), `MIS` target fix `alpha_m = 0.20` (`C2`), missed-gate logging (`C3`), Mondrian CQR (`C4`), stage timing/VRAM (`C5`), per-row exports (`C6`).
- **[CHANGELOG_rev3.md](CHANGELOG_rev3.md):** Snyder (2012) 1,046-series Car Parts dataset (`F1`), M5 Stage-1 gate miss rate (`F2`), two-way cluster bootstrap (`F3`), two-panel `fig6_timeseries_forecast_rev3` (`F4`), TSB-empirical mixture baseline (`F5`).
- **[CHANGELOG_rev4.md](CHANGELOG_rev4.md):** Extended `DeepAR` and `TFT` across M5 and Car Parts (`15` splits each) plus UCI `MIS` (`α = 0.20`) re-runs.
- **[results/rev5/CHANGELOG_rev5.md](results/rev5/CHANGELOG_rev5.md):** Pooled additive CQR controls (all days vs. positive days) on Car Parts and UCI.
- **[results/rev6/CHANGELOG_rev6.md](results/rev6/CHANGELOG_rev6.md):** Additive ACI updated on positive-demand days on UCI and Car Parts.
- **[results/rev7/CHANGELOG_rev7.md](results/rev7/CHANGELOG_rev7.md):** Re-ran all ACI variants in strict ascending calendar order (no look-ahead) across UCI, Car Parts, and M5 (500 series); regenerated Fig. 3; added Section 6.1 block bootstrap (`code/block_bootstrap_rev7.py`).
- **[results/rev8/CHANGELOG_rev8.md](results/rev8/CHANGELOG_rev8.md):** Split validation chronologically into tuning and calibration halves (`cal_share_of_val = 0.5`), added `rev8` calibration/series-stats exports, second-round analyses (`c4`, `c6`, `c8`, `c9`, `c13`), `rev8` Section 6.1 block bootstrap (`code/block_bootstrap_rev8.py`), and regenerated Fig. 3.

---

## 📜 Citation & License

This project is licensed under the [MIT License](LICENSE).
