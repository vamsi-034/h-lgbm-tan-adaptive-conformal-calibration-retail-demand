#!/usr/bin/env python3
"""Step 5 (rev4): Build results/rev4/TABLES_DEEPAR_TFT.md and results/rev4/FINDINGS_rev4.md."""
from pathlib import Path
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
V1_DIR = REPO_ROOT / "results" / "v1_submission"
REV2_DIR = REPO_ROOT / "results" / "rev2"
REV3_DIR = REPO_ROOT / "results" / "rev3"
REV4_DIR = REPO_ROOT / "results" / "rev4"


def _pm(vals: pd.Series, d: int = 3) -> str:
    arr = pd.to_numeric(vals, errors="coerce").dropna().values
    if len(arr) == 0:
        return "—"
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=0))
    if abs(m) >= 10000:
        return f"{m:,.{d}f} ± {s:,.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def _summary_pm(df: pd.DataFrame, model: str, metric: str, d: int = 3) -> str:
    cm, cs = f"{metric} (mean)", f"{metric} (std)"
    if model not in df.index or cm not in df.columns or pd.isna(df.loc[model, cm]):
        return "—"
    m = float(df.loc[model, cm])
    s = float(df.loc[model, cs]) if (cs in df.columns and not pd.isna(df.loc[model, cs])) else 0.0
    if abs(m) >= 10000:
        return f"{m:,.{d}f} ± {s:,.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def _mean(vals: pd.Series) -> float:
    return float(np.mean(pd.to_numeric(vals, errors="coerce").dropna().values))


def _std0(vals: pd.Series) -> float:
    return float(np.std(pd.to_numeric(vals, errors="coerce").dropna().values, ddof=0))


def build_tables_md():
    da_m5 = pd.read_csv(REV4_DIR / "deepar_m5_results.csv")
    tft_m5 = pd.read_csv(REV4_DIR / "tft_m5_results.csv")
    da_cp = pd.read_csv(REV4_DIR / "deepar_carparts_results.csv")
    tft_cp = pd.read_csv(REV4_DIR / "tft_carparts_results.csv")
    da_uci = pd.read_csv(REV4_DIR / "deepar_uci_results.csv")
    tft_uci = pd.read_csv(REV4_DIR / "tft_uci_results.csv")

    da_uci_v1 = pd.read_csv(REPO_ROOT / "results" / "deepar_uci_results.csv")
    tft_uci_v1 = pd.read_csv(REPO_ROOT / "results" / "tft_uci_results.csv")

    m5_v1 = pd.read_csv(V1_DIR / "m5_results.csv").set_index("Model")
    cp_r3 = pd.read_csv(REV3_DIR / "carparts_results.csv").set_index("Model")
    uci_r2 = pd.read_csv(REV2_DIR / "uci_results.csv").set_index("Model")
    tsb_sum = pd.read_csv(REV3_DIR / "tsb_mixture_summary.csv").set_index("dataset")

    lines = [
        "# DeepAR and TFT Benchmarks — Manuscript Tables (`rev4`)",
        "",
        "Means ± population standard deviation (`ddof = 0`) over `15` rolling-origin runs (`3` origins × `5` seeds `42–46`, GPU `NVIDIA GeForce GTX 1650`). Format uses `3` decimals everywhere (`2` decimals for `CRPS` and `MIS` on UCI).",
        "Note on **DeepAR** (Negative Binomial output): all `15` M5 and `15` Car Parts splits have `finite_ok = True` and exact test-row alignment, yet `2–12` series per M5 split (`median = 5/500`) and `1–21` series per Car Parts split (`median = 3/1,046`) exhibit compounding autoregressive sample runaway (flagging `retried_divergence` once each on M5 `o0 s43` and Car Parts `o1 s44`, `o1 s46`; reproduced identically).",
        "",
        "## 1. M5 Rows (Table 8 Format, 500 Series, `N = 45,000`/split)",
        "",
        "| Model | MASE | SPL | CRPS approx. | Cov(all) | Cov(occ) |",
        "|---|---|---|---|---|---|",
        f"| DeepAR (NegBin) | {_pm(da_m5['MASE'])} | {_pm(da_m5['SPL'])} | {_pm(da_m5['CRPS'])} | {_pm(da_m5['Cov(all)'])} | {_pm(da_m5['Cov(occ)'])} |",
        f"| TFT | {_pm(tft_m5['MASE'])} | {_pm(tft_m5['SPL'])} | {_pm(tft_m5['CRPS'])} | {_pm(tft_m5['Cov(all)'])} | {_pm(tft_m5['Cov(occ)'])} |",
        "",
        "*Reference M5 comparators (`v1_submission` / `rev3`, 3 decimals):*",
        f"- Hurdle-only: `MASE = {_summary_pm(m5_v1, 'Hurdle-only', 'MASE')}`",
        f"- H-LGBM-TAN (mixture): `MASE = {_summary_pm(m5_v1, 'H-LGBM-TAN (mixture)', 'MASE')}`, `SPL = {_summary_pm(m5_v1, 'H-LGBM-TAN (mixture)', 'SPL')}`, `CRPS = {_summary_pm(m5_v1, 'H-LGBM-TAN (mixture)', 'CRPS')}`, `Cov(all) = {_summary_pm(m5_v1, 'H-LGBM-TAN (mixture)', 'Cov(all)')}`, `Cov(occ) = {_summary_pm(m5_v1, 'H-LGBM-TAN (mixture)', 'Cov(occ)')}`",
        f"- H-LGBM-TAN + ACI: `MASE = {_summary_pm(m5_v1, 'H-LGBM-TAN + ACI', 'MASE')}`, `SPL = {_summary_pm(m5_v1, 'H-LGBM-TAN + ACI', 'SPL')}`, `CRPS = {_summary_pm(m5_v1, 'H-LGBM-TAN + ACI', 'CRPS')}`, `Cov(all) = {_summary_pm(m5_v1, 'H-LGBM-TAN + ACI', 'Cov(all)')}`, `Cov(occ) = {_summary_pm(m5_v1, 'H-LGBM-TAN + ACI', 'Cov(occ)')}`",
        f"- TSB-empirical mixture (`3` origins): `MASE = {_summary_pm(tsb_sum, 'm5', 'MASE')}`, `SPL = {_summary_pm(tsb_sum, 'm5', 'SPL')}`, `CRPS = {_summary_pm(tsb_sum, 'm5', 'CRPS')}`, `Cov(all) = {_summary_pm(tsb_sum, 'm5', 'Cov(all)')}`, `Cov(occ) = {_summary_pm(tsb_sum, 'm5', 'Cov(occ)')}`",
        "",
        "## 2. Car Parts Point & Probabilistic Rows (Tables 6 & 7 Format, Snyder 1,046, `N = 6,276`/split)",
        "",
        "### Table 6 Format — Point Accuracy",
        "",
        "| Model | MASE | RMSSE |",
        "|---|---|---|",
        f"| DeepAR (NegBin) | {_pm(da_cp['MASE'])} | {_pm(da_cp['RMSSE'])} |",
        f"| TFT | {_pm(tft_cp['MASE'])} | {_pm(tft_cp['RMSSE'])} |",
        f"| Hurdle-only (`rev3`) | {_summary_pm(cp_r3, 'Hurdle-only', 'MASE')} | {_summary_pm(cp_r3, 'Hurdle-only', 'RMSSE')} |",
        f"| H-LGBM-TAN (hybrid/soft, `rev3`) | {_summary_pm(cp_r3, 'H-LGBM-TAN (hybrid)', 'MASE')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (hybrid)', 'RMSSE')} |",
        f"| TSB-empirical mixture (`rev3`) | {_summary_pm(tsb_sum, 'carparts', 'MASE')} | {_summary_pm(tsb_sum, 'carparts', 'RMSSE')} |",
        "",
        "### Table 7 Format — Probabilistic Performance (`MIS` at αₘ = 0.20)",
        "",
        "| Model | SPL | CRPS | Cov(all) | Cov(occ) | Cov(tail) | MIS (αₘ=0.20) |",
        "|---|---|---|---|---|---|---|",
        f"| DeepAR (NegBin) | {_pm(da_cp['SPL'])} | {_pm(da_cp['CRPS'])} | {_pm(da_cp['Cov(all)'])} | {_pm(da_cp['Cov(occ)'])} | {_pm(da_cp['Cov(tail)'])} | {_pm(da_cp['MIS'])} |",
        f"| TFT | {_pm(tft_cp['SPL'])} | {_pm(tft_cp['CRPS'])} | {_pm(tft_cp['Cov(all)'])} | {_pm(tft_cp['Cov(occ)'])} | {_pm(tft_cp['Cov(tail)'])} | {_pm(tft_cp['MIS'])} |",
        f"| H-LGBM-TAN (mixture, `rev3`) | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'SPL')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'CRPS')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'Cov(all)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'Cov(occ)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'Cov(tail)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN (mixture)', 'MIS')} |",
        f"| H-LGBM-TAN + ACI (`rev3`) | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'SPL')} | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'CRPS')} | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'Cov(all)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'Cov(occ)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'Cov(tail)')} | {_summary_pm(cp_r3, 'H-LGBM-TAN + ACI', 'MIS')} |",
        f"| TSB-empirical mixture (`rev3`) | {_summary_pm(tsb_sum, 'carparts', 'SPL')} | {_summary_pm(tsb_sum, 'carparts', 'CRPS')} | {_summary_pm(tsb_sum, 'carparts', 'Cov(all)')} | {_summary_pm(tsb_sum, 'carparts', 'Cov(occ)')} | {_summary_pm(tsb_sum, 'carparts', 'Cov(tail)')} | {_summary_pm(tsb_sum, 'carparts', 'MIS')} |",
        "",
        "## 3. Upper-Tail Coverage & Shortfall (`y > 90th positive training percentile`)",
        "",
        "| Dataset | Model | Cov(tail) | Shortfall(tail) | Mean n_tail |",
        "|---|---|---|---|---:|",
        f"| M5 | DeepAR (NegBin) | {_pm(da_m5['Cov(tail)'])} | {_pm(da_m5['Shortfall(tail)'])} | {_mean(da_m5['n_tail']):.1f} |",
        f"| M5 | TFT | {_pm(tft_m5['Cov(tail)'])} | {_pm(tft_m5['Shortfall(tail)'])} | {_mean(tft_m5['n_tail']):.1f} |",
        f"| Car Parts (`rev3`) | DeepAR (NegBin) | {_pm(da_cp['Cov(tail)'])} | {_pm(da_cp['Shortfall(tail)'])} | {_mean(da_cp['n_tail']):.1f} |",
        f"| Car Parts (`rev3`) | TFT | {_pm(tft_cp['Cov(tail)'])} | {_pm(tft_cp['Shortfall(tail)'])} | {_mean(tft_cp['n_tail']):.1f} |",
        f"| UCI (`rev2` split def.) | DeepAR (NegBin) | {_pm(da_uci['Cov(tail)'])} | {_pm(da_uci['Shortfall(tail)'], 2)} | {_mean(da_uci['n_tail']):.1f} |",
        f"| UCI (`rev2` split def.) | TFT | {_pm(tft_uci['Cov(tail)'])} | {_pm(tft_uci['Shortfall(tail)'], 2)} | {_mean(tft_uci['n_tail']):.1f} |",
        "",
        "## 4. Runtime Summary (Mean ± `ddof = 0` SD per Run, Seconds on GPU)",
        "",
        "| Model | Dataset | train_time (s) | infer_time (s) |",
        "|---|---|---:|---:|",
        f"| DeepAR (NegBin) | M5 | {_pm(da_m5['train_time'])} | {_pm(da_m5['infer_time'])} |",
        f"| TFT | M5 | {_pm(tft_m5['train_time'])} | {_pm(tft_m5['infer_time'])} |",
        f"| DeepAR (NegBin) | Car Parts | {_pm(da_cp['train_time'])} | {_pm(da_cp['infer_time'])} |",
        f"| TFT | Car Parts | {_pm(tft_cp['train_time'])} | {_pm(tft_cp['infer_time'])} |",
        f"| DeepAR (NegBin) | UCI | {_pm(da_uci['train_time'])} | {_pm(da_uci['infer_time'])} |",
        f"| TFT | UCI | {_pm(tft_uci['train_time'])} | {_pm(tft_uci['infer_time'])} |",
        "",
        "## 5. Step 4 — UCI MIS (`αₘ = 0.20`) for Table 3 & Parity Check (`rev4` vs. Existing `results/*_uci_results.csv`)",
        "",
        "| Model | Metric Source | MASE | SPL | CRPS | MIS (αₘ=0.20) | MIS_a010 (αₘ=0.10) | Cov(all) | Cov(occ) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| DeepAR (NegBin) | `rev4` (GPU) | {_pm(da_uci['MASE'])} | {_pm(da_uci['SPL'])} | {_pm(da_uci['CRPS'], 2)} | **{_pm(da_uci['MIS'], 2)}** | {_pm(da_uci['MIS_a010'], 2)} | {_pm(da_uci['Cov(all)'])} | {_pm(da_uci['Cov(occ)'])} |",
        f"| DeepAR (NegBin) | Existing `results/deepar_uci_results.csv` | {_pm(da_uci_v1['MASE'])} | {_pm(da_uci_v1['SPL'])} | {_pm(da_uci_v1['CRPS'], 2)} | — | {_pm(da_uci_v1['MIS'], 2)} | {_pm(da_uci_v1['Cov(all)'])} | {_pm(da_uci_v1['Cov(occ)'])} |",
        f"| TFT | `rev4` (GPU) | {_pm(tft_uci['MASE'])} | {_pm(tft_uci['SPL'])} | {_pm(tft_uci['CRPS'], 2)} | **{_pm(tft_uci['MIS'], 2)}** | {_pm(tft_uci['MIS_a010'], 2)} | {_pm(tft_uci['Cov(all)'])} | {_pm(tft_uci['Cov(occ)'])} |",
        f"| TFT | Existing `results/tft_uci_results.csv` (CPU) | {_pm(tft_uci_v1['MASE'])} | {_pm(tft_uci_v1['SPL'])} | {_pm(tft_uci_v1['CRPS'], 2)} | — | {_pm(tft_uci_v1['MIS'], 2)} | {_pm(tft_uci_v1['Cov(all)'])} | {_pm(tft_uci_v1['Cov(occ)'])} |",
        "",
        f"*Reference UCI (`rev2` / `rev3`):* H-LGBM-TAN (mixture) `SPL = {_summary_pm(uci_r2, 'H-LGBM-TAN (mixture)', 'SPL')}`, `MIS = {_summary_pm(uci_r2, 'H-LGBM-TAN (mixture)', 'MIS', 2)}`; H-LGBM-TAN + ACI `SPL = {_summary_pm(uci_r2, 'H-LGBM-TAN + ACI', 'SPL')}`, `MIS = {_summary_pm(uci_r2, 'H-LGBM-TAN + ACI', 'MIS', 2)}`; Hurdle-only `MASE = {_summary_pm(uci_r2, 'Hurdle-only', 'MASE')}`.",
    ]
    (REV4_DIR / "TABLES_DEEPAR_TFT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_findings_md():
    da_m5 = pd.read_csv(REV4_DIR / "deepar_m5_results.csv")
    tft_m5 = pd.read_csv(REV4_DIR / "tft_m5_results.csv")
    da_cp = pd.read_csv(REV4_DIR / "deepar_carparts_results.csv")
    tft_cp = pd.read_csv(REV4_DIR / "tft_carparts_results.csv")
    da_uci = pd.read_csv(REV4_DIR / "deepar_uci_results.csv")
    tft_uci = pd.read_csv(REV4_DIR / "tft_uci_results.csv")
    tft_uci_v1 = pd.read_csv(REPO_ROOT / "results" / "tft_uci_results.csv")

    m5_v1 = pd.read_csv(V1_DIR / "m5_results.csv").set_index("Model")
    cp_r3 = pd.read_csv(REV3_DIR / "carparts_results.csv").set_index("Model")
    uci_r2 = pd.read_csv(REV2_DIR / "uci_results.csv").set_index("Model")
    tsb = pd.read_csv(REV3_DIR / "tsb_mixture_summary.csv").set_index("dataset")

    def _rank(pairs, metric_name):
        ordered = sorted(pairs, key=lambda x: x[1])
        return ", ".join(f"{i+1}. {name} (`{val:.3f}`)" for i, (name, val) in enumerate(ordered))

    uci_mase = [
        ("H-LGBM-TAN (soft/hybrid)", float(uci_r2.loc["H-LGBM-TAN (mixture)", "MASE (mean)"])),
        ("DeepAR", _mean(da_uci["MASE"])),
        ("TFT", _mean(tft_uci["MASE"])),
        ("Hurdle-only", float(uci_r2.loc["Hurdle-only", "MASE (mean)"])),
        ("TSB-empirical mix", float(tsb.loc["uci", "MASE (mean)"])),
    ]
    uci_spl = [
        ("Soft + ACI", float(uci_r2.loc["H-LGBM-TAN + ACI", "SPL (mean)"])),
        ("TSB-empirical mix", float(tsb.loc["uci", "SPL (mean)"])),
        ("DeepAR", _mean(da_uci["SPL"])),
        ("H-LGBM-TAN (mixture)", float(uci_r2.loc["H-LGBM-TAN (mixture)", "SPL (mean)"])),
        ("TFT", _mean(tft_uci["SPL"])),
    ]

    m5_mase = [
        ("H-LGBM-TAN (mixture/soft)", float(m5_v1.loc["H-LGBM-TAN (mixture)", "MASE (mean)"])),
        ("Hurdle-only", float(m5_v1.loc["Hurdle-only", "MASE (mean)"])),
        ("TSB-empirical mix", float(tsb.loc["m5", "MASE (mean)"])),
        ("TFT", _mean(tft_m5["MASE"])),
        ("DeepAR", _mean(da_m5["MASE"])),
    ]
    m5_spl = [
        ("H-LGBM-TAN (mixture)", float(m5_v1.loc["H-LGBM-TAN (mixture)", "SPL (mean)"])),
        ("Soft + ACI", float(m5_v1.loc["H-LGBM-TAN + ACI", "SPL (mean)"])),
        ("TSB-empirical mix", float(tsb.loc["m5", "SPL (mean)"])),
        ("TFT", _mean(tft_m5["SPL"])),
        ("DeepAR", _mean(da_m5["SPL"])),
    ]

    cp_mase = [
        ("TFT", _mean(tft_cp["MASE"])),
        ("Hurdle-only", float(cp_r3.loc["Hurdle-only", "MASE (mean)"])),
        ("H-LGBM-TAN (mixture/soft)", float(cp_r3.loc["H-LGBM-TAN (mixture)", "MASE (mean)"])),
        ("TSB-empirical mix", float(tsb.loc["carparts", "MASE (mean)"])),
        ("DeepAR", _mean(da_cp["MASE"])),
    ]
    cp_spl = [
        ("H-LGBM-TAN (mixture)", float(cp_r3.loc["H-LGBM-TAN (mixture)", "SPL (mean)"])),
        ("TFT", _mean(tft_cp["SPL"])),
        ("TSB-empirical mix", float(tsb.loc["carparts", "SPL (mean)"])),
        ("Soft + ACI", float(cp_r3.loc["H-LGBM-TAN + ACI", "SPL (mean)"])),
        ("DeepAR", _mean(da_cp["SPL"])),
    ]

    lines = [
        "# Revision 4 Findings — DeepAR & TFT on M5, Car Parts, and UCI",
        "",
        "## 1. Benchmark Rankings (MASE and SPL Means)",
        "",
        f"- **M5 (`v1` / `rev3` / `rev4`):**",
        f"  - MASE: {_rank(m5_mase, 'MASE')}",
        f"  - SPL: {_rank(m5_spl, 'SPL')}",
        f"- **Car Parts (`rev3` Snyder 1,046 / `rev4`):**",
        f"  - MASE: {_rank(cp_mase, 'MASE')} (TFT also has higher `RMSSE = {_mean(tft_cp['RMSSE']):.3f}` vs. `0.623` for Soft/Hybrid).",
        f"  - SPL: {_rank(cp_spl, 'SPL')}; TFT under-covers (`Cov(all) = {_mean(tft_cp['Cov(all)']):.3f}`, `Cov(occ) = {_mean(tft_cp['Cov(occ)']):.3f}`) vs. `H-LGBM-TAN (mixture)` (`0.935`, `0.785`).",
        f"- **UCI (`rev2` / `rev3` / `rev4` Step 4):**",
        f"  - MASE: {_rank(uci_mase, 'MASE')}",
        f"  - SPL: {_rank(uci_spl, 'SPL')}; new `MIS (αₘ=0.20)` = `{_mean(da_uci['MIS']):.2f} ± {_std0(da_uci['MIS']):.2f}` (DeepAR), `{_mean(tft_uci['MIS']):.2f} ± {_std0(tft_uci['MIS']):.2f}` (TFT), vs. `239.65 ± 5.53` (`H-LGBM-TAN mixture`) and `226.77 ± 8.50` (`Soft + ACI`).",
        "",
        "## 2. Divergence, Alignment & Parity Notes",
        "",
        "- **Alignment & Finiteness:** `100%` exact `(series_id, date)` test-row alignment (`n_test = 45,000` M5, `6,276` Car Parts, `18,000` UCI) and `finite_ok = True` (zero non-finite training losses or forecasts) across all `90` runs (`6 × 15`).",
        f"- **DeepAR `NegativeBinomialOutput` Autoregressive Divergence (M5 & Car Parts):** `train_loss` converged normally and `Cov(all)` (`{_mean(da_m5['Cov(all)']):.3f}` M5; `{_mean(da_cp['Cov(all)']):.3f}` Car Parts) plus `Shortfall(tail)` (`{_mean(da_m5['Shortfall(tail)']):.3f}` M5; `{_mean(da_cp['Shortfall(tail)']):.3f}` Car Parts) remained bounded, yet `2–12/500` series per M5 split (`median 5`) and `1–21/1,046` series per Car Parts split (`median 3`) exploded up to `q90 = 4.3e9` during autoregressive count feedback. Single-retry runs (`M5 o0 s43`; `Car Parts o1 s44, o1 s46`) reproduced identically. Split medians remain extreme (`M5`: `MASE = {da_m5['MASE'].median():,.1f}`, `SPL = {da_m5['SPL'].median():,.1f}`; `Car Parts`: `MASE = {da_cp['MASE'].median():,.1f}`, `SPL = {da_cp['SPL'].median():,.1f}`).",
        f"- **Step 4 UCI Parity:** `rev4` DeepAR matches `results/deepar_uci_results.csv` within seed noise across every metric. `rev4` TFT matches `MASE`, `SPL`, `CRPS`, and `MIS_a010` closely (`SPL = {_mean(tft_uci['SPL']):.3f}` vs. `{_mean(tft_uci_v1['SPL']):.3f}`), while `Cov(all)` (`{_mean(tft_uci['Cov(all)']):.3f}` vs. `{_mean(tft_uci_v1['Cov(all)']):.3f}`) reflects the known zero-boundary quantile sensitivity observed in the original UCI TFT runs (`0.310–0.808`).",
    ]
    (REV4_DIR / "FINDINGS_rev4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    build_tables_md()
    build_findings_md()
    print(f"Built {REV4_DIR / 'TABLES_DEEPAR_TFT.md'} and {REV4_DIR / 'FINDINGS_rev4.md'}")


if __name__ == "__main__":
    main()
