# H-LGBM-TAN: Hybrid LightGBM–Temporal Attention Network with Adaptive Conformal Calibration for Intermittent Retail Demand Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch](https://img.shields.io/badge/framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Model: LightGBM](https://img.shields.io/badge/model-LightGBM-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end framework combining **two-stage hurdle LightGBM classification**, **Bidirectional GRU Temporal Attention Network (BiGRU-TAN)** sequence regression, and **Adaptive Conformal Inference (ACI / CQR)** calibration for probabilistic forecasting of sparse, zero-inflated, and lumpy retail demand.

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

When a time series exhibits both $p \ge 1.32$ and high $CV^2$ (in our retail benchmark, $CV^2 = 35.8$), forecasting becomes an extreme challenge due to two competing statistical characteristics:

* **Extreme Zero-Inflation (Sparsity)**: In our processed UCI retail benchmark, **71.75% of daily observations are exact zeros**. Standard single-stage regression models (linear models, plain neural networks, or standard gradient boosting) minimize continuous squared or absolute loss by collapsing predictions toward the dominant zero mass. This creates systemic under-prediction of genuine sales while generating false continuous micro-demand signals on zero days.
* **Heavy-Tailed Volatility (Lumpiness)**: When transactions occur, order sizes span orders of magnitude—from single-unit purchases to massive institutional bulk orders of 500 to 4,000+ units. Traditional parametric assumptions (Gaussian, Poisson) fail to accommodate these heavy tails.
* **Uncertainty Calibration Failure**: Reliable inventory management requires valid prediction intervals (e.g., nominal 80% coverage) to compute safety stocks. Standard quantile regression often under-covers during active demand surges or explodes under non-stationary shifts.

---

## 🚀 The H-LGBM-TAN Solution

H-LGBM-TAN decouples the forecasting problem into distinct occurrence, magnitude, and calibration stages:

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: OCCURRENCE GATE & POINT ENSEMBLE (LightGBM)                            │
│  • Binary Classifier: Predicts P(Occurrence) on zero-inflated horizon            │
│  • Optimal Operating Threshold: Youden's J validation tuning (θ* ≈ 0.273)        │
│  • Point Ensemble: Fast gradient boosting baseline                               │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: TEMPORAL SEQUENCE MODELING & QUANTILE HEADS (BiGRU + Attention)         │
│  • Bidirectional GRU: Captures forward and backward temporal dependencies        │
│  • Temporal Attention Network (TAN): Multi-scale weighting across lag horizons    │
│  • Multi-Task Heads: Simultaneous conditional mean & pinball quantiles (q10, q90)│
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: COUPLING MECHANISMS & CONFORMAL CALIBRATION                             │
│  • Coupling: Hard, Soft, and Mixture gating: ŷ = P(Occ) · ŷ_active               │
│  • Conformalized Quantile Regression (CQR) & Adaptive Conformal Inference (ACI)  │
│  • Dynamically adjusts interval bounds to guarantee finite-sample (1-α) coverage │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Key Methodological Contributions

1. **Youden's $J$ Threshold Optimization**: Rather than applying a naive 0.5 decision cutoff that destroys sensitivity under 70%+ zeros, Stage 1 tunes $\theta^*$ via validation Youden's $J$ ($J = \text{TPR} - \text{FPR}$), yielding an optimal operating threshold ($\theta^* = 0.269 \pm 0.033$, $\text{AUC} = 0.775$).
2. **Multi-Head BiGRU-TAN**: Uses sequence history (rolling averages, cyclical calendar encodings, historical demand lags) to predict active demand magnitudes without contamination from zero-padded days.
3. **Conformal Coverage Guarantees**: Integrates online non-conformity updating (ACI) to adapt prediction intervals to distribution drift, ensuring rigorous $(1-\alpha)$ coverage across evaluation folds.
4. **Occurrence-Conditional Coverage Insights**: Reveals that while conformal calibration achieves nominal 80% unconditional coverage across the full time horizon, occurrence-conditional coverage ($Cov(occ)$) reflects the physical upper boundary of extreme discrete order spikes (e.g., 4,000 units).

---

## 📊 Benchmark Datasets & Results Summary

The architecture was evaluated across three distinct intermittent benchmarks:

1. **UCI Online Retail II**: 200 intermittent series (74,800 daily rows) evaluated across 15 rolling-origin runs (3 origins × 5 seeds; $N = 270,000$ test forecasts). 71.75% zero share, $CV^2 = 35.8$.
2. **Automotive Car Parts (Snyder 1,046 subset)**: 1,046 monthly spare-parts series (53,346 rows; 1998-01 to 2002-03) reconstructed via [build_carparts_snyder.py](code/build_carparts_snyder.py) from the Monash/Zenodo record `4656022` (`car_parts_dataset_with_missing_values.zip`: 2,674 raw series, 2,509 complete 51-month series, 1,046 retained under Snyder, Ord & Beaumont 2012 with $\ge 10$ positive months and $\ge 1$ positive month in the first and last 15 months; 59.05% zero share, $CV^2_+ = 0.561$, 758 series with $>50\%$ zeros and no extra zero-rate filter). Legacy unverified CSV is archived in `data/legacy/`.
3. **M5 Walmart Competition**: Scalability benchmark evaluating 500 intermittent retail series (plus Stage-1 gate miss-rate and TSB-empirical mixture evaluations in Revision 3).

### Representative Performance Comparison (UCI Retail)

| Model Family | Model Variant | MASE (Point) ↓ | SPL (80%) ↓ | Cov(all) | Cov(occ) | MIS ↓ |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Statistical Baselines** | Croston's Method | 1.309 | — | — | — | — |
| | Syntetos-Boylan (SBA) | 1.298 | — | — | — | — |
| | Teunter-Syntetos-Babai (TSB)| 1.329 | — | — | — | — |
| **Deep Learning Baselines** | DeepAR | 0.959 | 0.431 | 0.829 | 0.582 | 438.5 |
| | Temporal Fusion Transformer| 0.974 | 0.418 | 0.630 | 0.537 | 446.3 |
| **Proposed Framework** | H-LGBM-TAN (Hard Coupling) | 0.977 | 0.440 | 0.633 | 0.398 | 465.5 |
| | H-LGBM-TAN (Mixture Coupling)| 0.943 | 0.430 | 0.774 | 0.452 | 456.7 |
| | **H-LGBM-TAN (Soft + ACI)** | **0.943** | **0.416** | **0.801** | **0.627** | **403.1** |

* **MASE**: Mean Absolute Scaled Error (lower is better; $< 1.0$ outperforms naive in-sample persistence).
* **SPL**: Scaled Pinball Loss (probabilistic sharpness).
* **Cov(all)**: Unconditional 80% prediction interval coverage (target = 0.80).
* **Cov(occ)**: Occurrence-conditional coverage on non-zero demand days.
* **MIS**: Mean Interval Score (evaluates both coverage accuracy and interval tightness).

---

## 📁 Repository Structure

```
.
├── code/                      # Python implementations, benchmarks, and figure generators
│   ├── H_LGBM_TAN_v4.py       # Core H-LGBM-TAN implementation (Stage 1 + Stage 2 + Stage 3)
│   ├── deepar_baseline.py     # DeepAR comparative baseline
│   ├── tft_baseline.py        # Temporal Fusion Transformer comparative baseline
│   ├── m5_benchmark.py        # M5 Walmart benchmark suite
│   ├── m5_run_500.py          # M5 500-series scalability runner
│   ├── m5_run_1000.py         # M5 1000-series scalability runner
│   ├── m5_run_2000.py         # M5 2000-series scalability runner
│   ├── lambda_ablation.py     # Loss-weight lambda sensitivity experiments
│   ├── mixture_on_lgbm_qr.py  # Mixture coupling ablation without TAN
│   ├── stage1_diagnostics.py  # Stage 1 ROC/PR and pooled confusion-matrix diagnostics
│   ├── qn_diagnostic.py       # Conformal quantile calibration diagnostics
│   ├── plot_ts.py             # Publication 60-day illustrative forecast sequence generator (Fig. 6 rev3)
│   ├── generate_figures.py    # Figure generation pipeline
│   ├── build_carparts_snyder.py # Builds data/carparts_snyder1046.csv from Monash/Zenodo 4656022
│   ├── download_carparts.py   # Legacy helper script
│   └── rev3/                  # Revision 3 follow-up scripts
│       ├── m5_stage1_missrate.py    # Stage-1 gate miss rate on M5 (no TAN)
│       ├── tsb_mixture_baseline.py  # TSB-empirical zero-inflated mixture baseline
│       ├── bootstrap_two_way.py     # Combined runs x series & one-way cluster bootstraps
│       └── build_rev3_reports.py    # Generates rev3 comparison, manuscript tables & findings
├── data/                      # Clean processed datasets for rapid out-of-the-box execution
│   ├── uci_online_retail_processed.csv   # Processed UCI retail dataset
│   ├── carparts_snyder1046.csv           # Official Snyder (2012) 1,046-series Car Parts subset
│   ├── sample_forecast.csv               # 60-day rolling test sequence (Stock Code 16014)
│   └── legacy/                           # Archived unverified legacy CSV + README.md (unused)
├── results/                   # Tabulated experimental metric files and revision archives
│   ├── v1_submission/                    # Original submission CSV archive (unchanged)
│   ├── rev2/                             # Revision 2 outputs (final UCI runs, timing, predictions)
│   ├── rev3/                             # Revision 3 outputs (Snyder Car Parts, M5 S1, TSB-mix, 2-way bootstrap, reports)
│   ├── uci_results.csv                   # UCI fold-by-fold results across baselines and variants
│   ├── carparts_results.csv              # Car Parts benchmark evaluation metrics
│   ├── m5_results.csv                    # Walmart M5 benchmark metrics
│   ├── combined_results.csv              # Unified multi-dataset comparison
│   ├── results_summary.csv               # Aggregated metrics matching manuscript tables
│   ├── stage1_diagnostics_metrics.csv    # 15-fold Stage 1 classification diagnostics
│   ├── deepar_uci_results.csv            # DeepAR evaluation outputs
│   ├── tft_uci_results.csv               # TFT evaluation outputs
│   ├── mixture_on_lgbm_qr_uci_runs.csv   # UCI Mixture-without-TAN ablation runs
│   ├── mixture_on_lgbm_qr_carparts_runs.csv # Car Parts Mixture-without-TAN runs
│   ├── lambda_ablation_uci_results.csv   # UCI 15-run lambda sensitivity results
│   └── lambda_ablation_carparts_results.csv # Car Parts 15-run lambda sensitivity results
├── figures/                   # Publication-ready diagnostic and architectural figures (300 DPI)
│   ├── fig1_architecture.png             # Figure 1: 3-Stage H-LGBM-TAN Architecture
│   ├── fig2_workflow.png                 # Figure 2: Experimental Methodology Pipeline
│   ├── fig3_stage1_roc_pr.png            # Figure 3: Stage 1 ROC and PR Diagnostic Curves
│   ├── fig4_occurrence_confusion_matrix.png # Figure 4: Pooled 270,000-sample Confusion Matrix
│   ├── fig5_data_sparsity.jpg            # Figure 5: Sparsity & Heavy-Tailed Volatility Distribution
│   ├── fig6_m5_scalability.png           # M5 Multi-Scale Benchmark & Log-SPL Stability
│   ├── fig6_timeseries_forecast_rev3.png # Revision 3 two-panel 60-day illustrative forecast (Stock Code 16014)
│   ├── fig6_timeseries_forecast_rev3.pdf # Revision 3 Figure 6 (Vector PDF)
│   ├── fig7_timeseries_forecast.png      # Legacy Figure 7: 60-Day Illustrative Forecast Sequence
│   ├── fig7_timeseries_forecast.pdf      # Legacy Figure 7 (Vector PDF)
│   ├── architecture_diagram.html         # Interactive visual architecture diagram
│   └── supplementary/                    # Auxiliary ablation and metric bar charts
├── CHANGELOG_rev2.md          # Revision 2 changelog
├── CHANGELOG_rev3.md          # Revision 3 changelog
├── requirements.txt           # Python dependency specifications
└── README.md                  # Project documentation
```

---

## 🛠️ Quickstart & Execution

### 1. Installation

```bash
git clone https://github.com/vamsi-034/h-lgbm-tan-adaptive-conformal-calibration-retail-demand.git
cd h-lgbm-tan-adaptive-conformal-calibration-retail-demand
pip install -r requirements.txt
```

### 2. Build Datasets & Run Main / Revision 3 Scripts
```bash
# Reconstruct official Snyder (2012) 1,046-series Car Parts subset from Zenodo 4656022
python code/build_carparts_snyder.py

# Run main pipeline (outputs default to results/rev3/; pass --dataset uci or carparts)
cd code
python H_LGBM_TAN_v4.py --dataset carparts
python lambda_ablation.py --dataset carparts
python mixture_on_lgbm_qr.py --dataset carparts

# Revision 3 analyses & reports
python rev3/m5_stage1_missrate.py
python rev3/tsb_mixture_baseline.py --datasets uci carparts m5
python rev3/bootstrap_two_way.py --datasets uci carparts
python rev3/build_rev3_reports.py
```

### 3. Run Additional Deep Learning & Scalability Baselines
```bash
python code/deepar_baseline.py
python code/tft_baseline.py
python code/m5_benchmark.py
```

### 4. Reproduce Figures
Generate all publication-grade figures:

```bash
# Generate architecture and diagnostic plots
python code/generate_figures.py

# Generate two-panel calendar-date illustrative forecast plot (fig6_timeseries_forecast_rev3)
python code/plot_ts.py
```

---

## 📜 Citation & License

This project is licensed under the [MIT License](LICENSE).
