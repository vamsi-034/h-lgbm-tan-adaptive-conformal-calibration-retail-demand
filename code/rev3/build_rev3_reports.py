#!/usr/bin/env python3
"""F6: Build all rev3 reports from v1_submission, rev2 (UCI), and rev3 (CarParts, M5 Stage1, TSB-mix, bootstrap):
  1. results/rev3/NUMBERS_CARPARTS_OLD_vs_NEW.md
  2. results/rev3/TABLES_FOR_MANUSCRIPT.md
  3. results/rev3/FINDINGS_rev3.md
"""
from pathlib import Path
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V1_DIR = REPO_ROOT / "results" / "v1_submission"
REV2_DIR = REPO_ROOT / "results" / "rev2"
REV3_DIR = REPO_ROOT / "results" / "rev3"


def _fmt(m, s, d=3):
    if pd.isna(m):
        return "—"
    if pd.isna(s):
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def _bold_diff(metric: str, old_m: float, new_m: float) -> bool:
    if pd.isna(old_m) or pd.isna(new_m):
        return False
    diff = abs(new_m - old_m)
    if metric in ("CRPS", "MIS", "MIS_a010"):
        return diff > 0.01 * max(abs(old_m), 1e-12)
    return diff > 0.005


def build_carparts_comparison():
    v1 = pd.read_csv(V1_DIR / "carparts_results.csv").set_index("Model")
    r2 = pd.read_csv(REV2_DIR / "carparts_results.csv").set_index("Model")
    r3 = pd.read_csv(REV3_DIR / "carparts_results.csv").set_index("Model")

    lines = [
        "# Car Parts: Old (`v1_submission` / `rev2`) vs. New Snyder 1,046 (`rev3`)",
        "",
        "Means ± population standard deviation (`ddof = 0`, 15 runs). `rev2` matched `v1_submission` to `0.0000` on every existing metric; `rev3` replaces the unverified `data/carparts.csv` with the official Snyder, Ord & Beaumont (2012) 1,046-series subset (`data/carparts_snyder1046.csv`, Monash/Zenodo 4656022). **Bold** marks `|rev3 − rev2| > 0.005` (or `> 1%` relative change for `CRPS` and `MIS`).",
        "",
        "## 1. Main Pipeline Models (`carparts_results.csv`)",
        "",
        "| Model | Metric | v1_submission | rev2 (legacy CSV) | rev3 (Snyder 1,046) | Diff (rev3 − rev2) | Rel (%) |",
        "|---|---|---|---|---|---:|---:|",
    ]

    metrics = ["MASE", "RMSSE", "SPL", "CRPS", "MIS", "MIS_a010", "SPEC", "Cov(all)", "Cov(occ)",
               "Cov(tail)", "Shortfall(tail)", "Qn", "val_missed_frac", "test_missed_frac"]

    for model in r3.index:
        for m in metrics:
            cm, cs = f"{m} (mean)", f"{m} (std)"
            v1_str = _fmt(v1.loc[model, cm], v1.loc[model, cs]) if (model in v1.index and cm in v1.columns) else "—"
            r2_str = _fmt(r2.loc[model, cm], r2.loc[model, cs]) if (model in r2.index and cm in r2.columns) else "—"
            r3_val = r3.loc[model, cm] if cm in r3.columns else np.nan
            r3_std = r3.loc[model, cs] if cs in r3.columns else np.nan
            r3_str = _fmt(r3_val, r3_std)
            if v1_str == "—" and r2_str == "—" and r3_str == "—":
                continue

            r2_val = r2.loc[model, cm] if (model in r2.index and cm in r2.columns) else np.nan
            if pd.isna(r2_val) or pd.isna(r3_val):
                diff_str, rel_str = "—", "—"
            else:
                diff = float(r3_val - r2_val)
                rel = 100.0 * abs(diff) / abs(r2_val) if r2_val != 0 else np.nan
                diff_str = f"{diff:+.4f}"
                rel_str = f"{rel:.2f}%" if not pd.isna(rel) else "—"
                if _bold_diff(m, float(r2_val), float(r3_val)):
                    r3_str = f"**{r3_str}**"
                    diff_str = f"**{diff_str}**"
            lines.append(f"| {model} | {m} | {v1_str} | {r2_str} | {r3_str} | {diff_str} | {rel_str} |")

    # Table 5 (lambda ablation)
    lines += [
        "",
        "## 2. Stage 2 Loss-Weight Sweep (Table 5 Car Parts: `lambda_ablation_carparts_results.csv`)",
        "",
        "| λ | Metric | Old (v1_submission) | New (rev3 Snyder 1,046) | Diff (rev3 − v1) | Rel (%) |",
        "|---|---|---|---|---:|---:|",
    ]
    lam_v1 = pd.read_csv(V1_DIR / "lambda_ablation_carparts_results.csv")
    lam_r3 = pd.read_csv(REV3_DIR / "lambda_ablation_carparts_results.csv")
    for lv in sorted(lam_r3["lambda"].unique()):
        s1 = lam_v1[lam_v1["lambda"] == lv]
        s3 = lam_r3[lam_r3["lambda"] == lv]
        for m in ["SPL", "MSE"]:
            m1, sd1 = float(s1[m].mean()), float(s1[m].std(ddof=0))
            m3, sd3 = float(s3[m].mean()), float(s3[m].std(ddof=0))
            diff = m3 - m1
            rel = 100.0 * abs(diff) / abs(m1) if m1 != 0 else np.nan
            o_s, n_s = _fmt(m1, sd1), _fmt(m3, sd3)
            d_s = f"{diff:+.4f}"
            if _bold_diff(m, m1, m3):
                n_s, d_s = f"**{n_s}**", f"**{d_s}**"
            lines.append(f"| {lv} | {m} | {o_s} | {n_s} | {d_s} | {rel:.2f}% |")

    # Table 10 (Mixture on LGBM-QR)
    lines += [
        "",
        "## 3. Mixture Without TAN Ablation (Table 10 Car Parts: `mixture_on_lgbm_qr_carparts_runs.csv`)",
        "",
        "| Model | Metric | Old (v1_submission) | New (rev3 Snyder 1,046) | Diff (rev3 − v1) | Rel (%) |",
        "|---|---|---|---|---:|---:|",
    ]
    mix_v1 = pd.read_csv(V1_DIR / "mixture_on_lgbm_qr_carparts_runs.csv")
    mix_r3 = pd.read_csv(REV3_DIR / "mixture_on_lgbm_qr_carparts_runs.csv")
    for mdl in ["Hurdle-LGBM-QR (hard gate)", "Mixture on LGBM-QR"]:
        s1 = mix_v1[mix_v1["model"] == mdl]
        s3 = mix_r3[mix_r3["model"] == mdl]
        for m in ["SPL", "CRPS", "Cov(all)", "Cov(occ)"]:
            m1, sd1 = float(s1[m].mean()), float(s1[m].std(ddof=0))
            m3, sd3 = float(s3[m].mean()), float(s3[m].std(ddof=0))
            diff = m3 - m1
            rel = 100.0 * abs(diff) / abs(m1) if m1 != 0 else np.nan
            o_s, n_s, d_s = _fmt(m1, sd1), _fmt(m3, sd3), f"{diff:+.4f}"
            if _bold_diff(m, m1, m3):
                n_s, d_s = f"**{n_s}**", f"**{d_s}**"
            lines.append(f"| {mdl} | {m} | {o_s} | {n_s} | {d_s} | {rel:.2f}% |")

    for m in ["SPL", "CRPS", "Cov(all)", "Cov(occ)"]:
        cm, cs = f"{m} (mean)", f"{m} (std)"
        m1, sd1 = float(v1.loc["H-LGBM-TAN (mixture)", cm]), float(v1.loc["H-LGBM-TAN (mixture)", cs])
        m3, sd3 = float(r3.loc["H-LGBM-TAN (mixture)", cm]), float(r3.loc["H-LGBM-TAN (mixture)", cs])
        diff = m3 - m1
        rel = 100.0 * abs(diff) / abs(m1) if m1 != 0 else np.nan
        o_s, n_s, d_s = _fmt(m1, sd1), _fmt(m3, sd3), f"{diff:+.4f}"
        if _bold_diff(m, m1, m3):
            n_s, d_s = f"**{n_s}**", f"**{d_s}**"
        lines.append(f"| H-LGBM-TAN (mixture) | {m} | {o_s} | {n_s} | {d_s} | {rel:.2f}% |")

    text = "\n".join(lines) + "\n"
    (REV3_DIR / "NUMBERS_CARPARTS_OLD_vs_NEW.md").write_text(text, encoding="utf-8")


def build_manuscript_tables():
    uci_r2 = pd.read_csv(REV2_DIR / "uci_results.csv").set_index("Model")
    cp_r3 = pd.read_csv(REV3_DIR / "carparts_results.csv").set_index("Model")
    m5_v1 = pd.read_csv(V1_DIR / "m5_results.csv").set_index("Model")
    tsb_sum = pd.read_csv(REV3_DIR / "tsb_mixture_summary.csv").set_index("dataset")
    m5_s1 = pd.read_csv(REV3_DIR / "m5_stage1_missrate_summary.csv").set_index("metric")

    def _c(df, model, m, d=3):
        return _fmt(df.loc[model, f"{m} (mean)"], df.loc[model, f"{m} (std)"], d=d)

    lines = [
        "# Ready-to-Copy Manuscript Tables (`rev3`)",
        "",
        "Means ± population sd (`ddof = 0`), 3 decimals (2 decimals for CRPS/MIS). Car Parts uses Snyder 1,046 (`rev3`); UCI uses `rev2`; TSB-empirical mixture reports mean ± `ddof = 0` sd over 3 deterministic rolling origins.",
        "",
        "## Table 6 — Car Parts Point Forecast Accuracy (`rev3`, Snyder 1,046)",
        "",
        "| Model | MASE | RMSSE |",
        "|---|---|---|",
    ]
    for m in ["Croston", "SBA", "TSB", "Plain Ens.", "Hurdle-only", "H-LGBM-TAN (hard)", "H-LGBM-TAN (soft)", "H-LGBM-TAN (hybrid)"]:
        lines.append(f"| {m} | {_c(cp_r3, m, 'MASE')} | {_c(cp_r3, m, 'RMSSE')} |")
    lines.append(f"| TSB-empirical mixture | {_c(tsb_sum, 'carparts', 'MASE')} | {_c(tsb_sum, 'carparts', 'RMSSE')} |")

    lines += [
        "",
        "## Table 7 — Car Parts Probabilistic Performance (`rev3`, Snyder 1,046)",
        "",
        "| Model | SPL | CRPS | MIS (αₘ=0.20) | Cov(all) | Cov(occ) | Cov(tail) |",
        "|---|---|---|---|---|---|---|",
    ]
    t7_models = [
        "Naive Prob.", "Hurdle-LGBM-QR", "H-LGBM-TAN (hard)", "H-LGBM-TAN (soft)",
        "H-LGBM-TAN (hybrid)", "H-LGBM-TAN (mixture)", "H-LGBM-TAN + CQR",
        "H-LGBM-TAN + ACI", "H-LGBM-TAN + AgACI", "H-LGBM-TAN Hybrid + CQR",
        "H-LGBM-TAN Hybrid + ACI", "H-LGBM-TAN Hybrid + Mondrian CQR", "H-LGBM-TAN Soft + Mondrian CQR",
    ]
    for m in t7_models:
        lines.append(
            f"| {m} | {_c(cp_r3, m, 'SPL')} | {_c(cp_r3, m, 'CRPS', 2)} | {_c(cp_r3, m, 'MIS', 2)} | "
            f"{_c(cp_r3, m, 'Cov(all)')} | {_c(cp_r3, m, 'Cov(occ)')} | {_c(cp_r3, m, 'Cov(tail)')} |"
        )
    lines.append(
        f"| TSB-empirical mixture | {_c(tsb_sum, 'carparts', 'SPL')} | {_c(tsb_sum, 'carparts', 'CRPS', 2)} | "
        f"{_c(tsb_sum, 'carparts', 'MIS', 2)} | {_c(tsb_sum, 'carparts', 'Cov(all)')} | "
        f"{_c(tsb_sum, 'carparts', 'Cov(occ)')} | {_c(tsb_sum, 'carparts', 'Cov(tail)')} |"
    )

    lines += [
        "",
        "## Table 8 — Car Parts ACI Sensitivity & AgACI (`rev3`, Snyder 1,046)",
        "",
        "| Method / γ | Cov(all) | Cov(occ) |",
        "|---|---|---|",
    ]
    for m in [f"H-LGBM-TAN + ACI (g={g})" for g in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]] + ["H-LGBM-TAN + AgACI"]:
        lines.append(f"| {m} | {_c(cp_r3, m, 'Cov(all)')} | {_c(cp_r3, m, 'Cov(occ)')} |")

    lines += [
        "",
        "## Table 5 — Car Parts Stage 2 Loss Weight λ Sweep (`rev3`)",
        "",
        "| λ | Car Parts SPL (`rev3`) | Car Parts MSE (`rev3`) | UCI SPL (`v1`) | UCI MSE (`v1`) |",
        "|---|---|---|---|---|",
    ]
    lam_cp = pd.read_csv(REV3_DIR / "lambda_ablation_carparts_results.csv")
    lam_uci = pd.read_csv(V1_DIR / "lambda_ablation_uci_results.csv")
    for lv in [0.1, 0.5, 0.9]:
        sc, su = lam_cp[lam_cp["lambda"] == lv], lam_uci[lam_uci["lambda"] == lv]
        lines.append(
            f"| {lv} | {_fmt(sc['SPL'].mean(), sc['SPL'].std(ddof=0))} | {_fmt(sc['MSE'].mean(), sc['MSE'].std(ddof=0))} | "
            f"{_fmt(su['SPL'].mean(), su['SPL'].std(ddof=0))} | {_fmt(su['MSE'].mean(), su['MSE'].std(ddof=0))} |"
        )

    lines += [
        "",
        "## Table 10 — Car Parts Mixture Without TAN Ablation (`rev3`)",
        "",
        "| Model | SPL | CRPS | Cov(all) | Cov(occ) |",
        "|---|---|---|---|---|",
    ]
    mix_cp = pd.read_csv(REV3_DIR / "mixture_on_lgbm_qr_carparts_runs.csv")
    for mdl in ["Hurdle-LGBM-QR (hard gate)", "Mixture on LGBM-QR"]:
        sub = mix_cp[mix_cp["model"] == mdl]
        lines.append(
            f"| {mdl} | {_fmt(sub['SPL'].mean(), sub['SPL'].std(ddof=0))} | {_fmt(sub['CRPS'].mean(), sub['CRPS'].std(ddof=0), 2)} | "
            f"{_fmt(sub['Cov(all)'].mean(), sub['Cov(all)'].std(ddof=0))} | {_fmt(sub['Cov(occ)'].mean(), sub['Cov(occ)'].std(ddof=0))} |"
        )
    lines.append(
        f"| H-LGBM-TAN (mixture) | {_c(cp_r3, 'H-LGBM-TAN (mixture)', 'SPL')} | {_c(cp_r3, 'H-LGBM-TAN (mixture)', 'CRPS', 2)} | "
        f"{_c(cp_r3, 'H-LGBM-TAN (mixture)', 'Cov(all)')} | {_c(cp_r3, 'H-LGBM-TAN (mixture)', 'Cov(occ)')} |"
    )

    lines += [
        "",
        "## Table 11 — Cross-Dataset Conformal Calibration Instability & Gate Miss Rates",
        "",
        "| Dataset | Hybrid + CQR SPL | Hybrid + ACI SPL | Soft + ACI SPL | val_missed_frac | test_missed_frac | Hybrid + CQR Qₙ |",
        "|---|---|---|---|---|---|---|",
        f"| UCI (`rev2`) | {_c(uci_r2, 'H-LGBM-TAN Hybrid + CQR', 'SPL')} | {_c(uci_r2, 'H-LGBM-TAN Hybrid + ACI', 'SPL', 2)} | {_c(uci_r2, 'H-LGBM-TAN + ACI', 'SPL')} | {_c(uci_r2, 'H-LGBM-TAN Hybrid + CQR', 'val_missed_frac')} | {_c(uci_r2, 'H-LGBM-TAN Hybrid + CQR', 'test_missed_frac')} | {_c(uci_r2, 'H-LGBM-TAN Hybrid + CQR', 'Qn')} |",
        f"| Car Parts (`rev3`) | {_c(cp_r3, 'H-LGBM-TAN Hybrid + CQR', 'SPL', 2)} | {_c(cp_r3, 'H-LGBM-TAN Hybrid + ACI', 'SPL', 2)} | {_c(cp_r3, 'H-LGBM-TAN + ACI', 'SPL')} | {_c(cp_r3, 'H-LGBM-TAN Hybrid + CQR', 'val_missed_frac')} | {_c(cp_r3, 'H-LGBM-TAN Hybrid + CQR', 'test_missed_frac')} | {_c(cp_r3, 'H-LGBM-TAN Hybrid + CQR', 'Qn', 2)} |",
        f"| M5 (`v1` + `F2`) | {_c(m5_v1, 'H-LGBM-TAN Hybrid + CQR', 'SPL', 2)} | {_c(m5_v1, 'H-LGBM-TAN Hybrid + ACI', 'SPL', 2)} | {_c(m5_v1, 'H-LGBM-TAN + ACI', 'SPL')} | {m5_s1.loc['val_missed_frac', 'formatted']} | {m5_s1.loc['test_missed_frac', 'formatted']} | not computed |",
    ]

    lines += [
        "",
        "## Table 5b — Computational Time & Memory (UCI `rev2` & Car Parts `rev3`)",
        "",
        "| Metric | UCI (`rev2`) | Car Parts (`rev3`) |",
        "|---|---|---|",
    ]
    t_uci = pd.read_csv(REV2_DIR / "uci_timing_runs.csv")
    t_cp = pd.read_csv(REV3_DIR / "carparts_timing_runs.csv")
    t_specs = [
        ("Stage 1 fit (s)", "t_stage1_fit", 2),
        ("Stage 1 predict (s)", "t_stage1_pred", 3),
        ("LGBM-QR fit (s)", "t_lgbmqr_fit", 2),
        ("LGBM-QR predict (s)", "t_lgbmqr_pred", 3),
        ("TAN fit (s)", "t_tan_fit", 2),
        ("TAN predict val (s)", "t_tan_val_pred", 2),
        ("TAN predict test (s)", "t_tan_pred", 2),
        ("Calibration all (s)", "t_calib", 2),
        ("Stage 1 latency (ms / 1k)", "lat_stage1_ms", 2),
        ("TAN latency (ms / 1k)", "lat_tan_ms", 1),
        ("Full inference latency Stage1+TAN (ms / 1k)", "lat_full_ms", 1),
        ("Hurdle-only total (s)", "t_hurdle_only", 2),
        ("Full-pipeline total (s)", "t_full_pipeline", 1),
        ("Ratio Full / Hurdle-only (x)", "ratio_full_vs_hurdle", 2),
        ("CPU RSS mean ± sd / max (MB)", "cpu_rss_mb", 0),
        ("GPU VRAM peak max (MB)", "gpu_vram_mb", 0),
    ]
    for lbl, col, dec in t_specs:
        if col == "gpu_vram_mb":
            u_str = f"{t_uci[col].max():.0f}"
            c_str = f"{t_cp[col].max():.0f}"
        elif col == "cpu_rss_mb":
            u_str = f"{t_uci[col].mean():.0f} ± {t_uci[col].std(ddof=0):.0f} (max {t_uci[col].max():.0f})"
            c_str = f"{t_cp[col].mean():.0f} ± {t_cp[col].std(ddof=0):.0f} (max {t_cp[col].max():.0f})"
        else:
            u_str = _fmt(t_uci[col].mean(), t_uci[col].std(ddof=0), dec)
            c_str = _fmt(t_cp[col].mean(), t_cp[col].std(ddof=0), dec)
        lines.append(f"| {lbl} | {u_str} | {c_str} |")

    lines += [
        "",
        "## New Table — Upper-Tail Coverage and Shortfall (`y > 90th positive training percentile`)",
        "",
        "| Dataset | Model | Cov(tail) | Shortfall(tail) |",
        "|---|---|---|---|",
    ]
    tail_models = [
        "H-LGBM-TAN (mixture)", "H-LGBM-TAN + ACI", "H-LGBM-TAN + AgACI",
        "H-LGBM-TAN (hybrid)", "H-LGBM-TAN Hybrid + Mondrian CQR",
    ]
    for ds_lbl, df_ds, ds_key in [("UCI (`rev2`)", uci_r2, "uci"), ("Car Parts (`rev3`)", cp_r3, "carparts")]:
        for m in tail_models:
            lines.append(f"| {ds_lbl} | {m} | {_c(df_ds, m, 'Cov(tail)')} | {_c(df_ds, m, 'Shortfall(tail)', 2)} |")
        lines.append(f"| {ds_lbl} | TSB-empirical mixture (3 origins) | {_c(tsb_sum, ds_key, 'Cov(tail)')} | {_c(tsb_sum, ds_key, 'Shortfall(tail)', 2)} |")

    lines += [
        "",
        "## New Table — TSB-Empirical Mixture Baseline Across All Three Benchmarks (Deterministic, 3 Origins)",
        "",
        "| Dataset | MASE | RMSSE | SPL | CRPS | MIS (αₘ=0.20) | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in ["uci", "carparts", "m5"]:
        lines.append(
            f"| {ds} | {_c(tsb_sum, ds, 'MASE')} | {_c(tsb_sum, ds, 'RMSSE')} | {_c(tsb_sum, ds, 'SPL')} | "
            f"{_c(tsb_sum, ds, 'CRPS', 2)} | {_c(tsb_sum, ds, 'MIS', 2)} | {_c(tsb_sum, ds, 'Cov(all)')} | "
            f"{_c(tsb_sum, ds, 'Cov(occ)')} | {_c(tsb_sum, ds, 'Cov(tail)')} | {_c(tsb_sum, ds, 'Shortfall(tail)', 2)} |"
        )

    lines += [
        "",
        "## New Table — Two-Way (Runs × Series) and One-Way Bootstrap 95% CIs (5,000 Resamples, Seed 0)",
        "",
        "| Dataset | Comparison | Method | Mean Diff | 95% CI | Excludes 0? |",
        "|---|---|---|---|---|---|",
    ]
    boot = pd.read_csv(REV3_DIR / "bootstrap_two_way.csv")
    for _, r in boot.iterrows():
        excl = "Yes" if (r["ci_low"] > 0 or r["ci_high"] < 0) else "No"
        lines.append(
            f"| {r['dataset']} | {r['comparison']} | {r['method']} | "
            f"{r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {excl} |"
        )

    (REV3_DIR / "TABLES_FOR_MANUSCRIPT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_findings_rev3():
    cp = pd.read_csv(REV3_DIR / "carparts_results.csv").set_index("Model")
    uci = pd.read_csv(REV2_DIR / "uci_results.csv").set_index("Model")
    tsb = pd.read_csv(REV3_DIR / "tsb_mixture_summary.csv").set_index("dataset")
    m5_s1 = pd.read_csv(REV3_DIR / "m5_stage1_missrate_summary.csv").set_index("metric")
    mix_cp = pd.read_csv(REV3_DIR / "mixture_on_lgbm_qr_carparts_runs.csv")
    mix_uci = pd.read_csv(V1_DIR / "mixture_on_lgbm_qr_uci_runs.csv")
    boot = pd.read_csv(REV3_DIR / "bootstrap_two_way.csv")

    mix_cp_qr = mix_cp[mix_cp["model"] == "Mixture on LGBM-QR"]
    mix_uci_qr = mix_uci[mix_uci["model"] == "Mixture on LGBM-QR"]

    hyb_spl = cp.loc["H-LGBM-TAN (hybrid)", "SPL (mean)"]
    hyb_cqr_spl = cp.loc["H-LGBM-TAN Hybrid + CQR", "SPL (mean)"]
    ratio_cqr = hyb_cqr_spl / hyb_spl

    lines = [
        "# Revision 3 — Key Findings Summary",
        "",
        "## 1. Car Parts (Snyder 1,046 Subset from Zenodo 4656022): Do Conclusions Hold?",
        "",
        f"- **Hybrid + CQR instability persists:** Uncalibrated `H-LGBM-TAN (hybrid)` achieves SPL `{hyb_spl:.3f} ± {cp.loc['H-LGBM-TAN (hybrid)', 'SPL (std)']:.3f}`, whereas `Hybrid + CQR` reaches `{hyb_cqr_spl:.2f} ± {cp.loc['H-LGBM-TAN Hybrid + CQR', 'SPL (std)']:.2f}` (**{ratio_cqr:.1f}×** uncalibrated) and `Hybrid + ACI` reaches `{cp.loc['H-LGBM-TAN Hybrid + ACI', 'SPL (mean)']:.2f} ± {cp.loc['H-LGBM-TAN Hybrid + ACI', 'SPL (std)']:.2f}` (`Qn = {cp.loc['H-LGBM-TAN Hybrid + CQR', 'Qn (mean)']:.2f}`, `val_missed = {cp.loc['H-LGBM-TAN Hybrid + CQR', 'val_missed_frac (mean)']:.3f}`, `test_missed = {cp.loc['H-LGBM-TAN Hybrid + CQR', 'test_missed_frac (mean)']:.3f}`).",
        f"- **Mixture leads Car Parts SPL:** `H-LGBM-TAN (mixture)` achieves the lowest Car Parts SPL at `{cp.loc['H-LGBM-TAN (mixture)', 'SPL (mean)']:.3f} ± {cp.loc['H-LGBM-TAN (mixture)', 'SPL (std)']:.3f}` (`CRPS = {cp.loc['H-LGBM-TAN (mixture)', 'CRPS (mean)']:.3f}`, `Cov(all) = {cp.loc['H-LGBM-TAN (mixture)', 'Cov(all) (mean)']:.3f}`, `Cov(occ) = {cp.loc['H-LGBM-TAN (mixture)', 'Cov(occ) (mean)']:.3f}`, `Cov(tail) = {cp.loc['H-LGBM-TAN (mixture)', 'Cov(tail) (mean)']:.3f}`), ahead of `H-LGBM-TAN + AgACI` (`{cp.loc['H-LGBM-TAN + AgACI', 'SPL (mean)']:.3f}`), `H-LGBM-TAN + ACI` (`{cp.loc['H-LGBM-TAN + ACI', 'SPL (mean)']:.3f}`, `Cov(occ) = {cp.loc['H-LGBM-TAN + ACI', 'Cov(occ) (mean)']:.3f}`), and `TSB-empirical mixture` (`{tsb.loc['carparts', 'SPL (mean)']:.3f}`).",
        f"- **Mondrian CQR is stable:** Both `Hybrid + Mondrian CQR` (`SPL = {cp.loc['H-LGBM-TAN Hybrid + Mondrian CQR', 'SPL (mean)']:.3f}`, `Cov(all) = {cp.loc['H-LGBM-TAN Hybrid + Mondrian CQR', 'Cov(all) (mean)']:.3f}`, `Cov(occ) = {cp.loc['H-LGBM-TAN Hybrid + Mondrian CQR', 'Cov(occ) (mean)']:.3f}`) and `Soft + Mondrian CQR` (`SPL = {cp.loc['H-LGBM-TAN Soft + Mondrian CQR', 'SPL (mean)']:.3f}`, `Cov(all) = {cp.loc['H-LGBM-TAN Soft + Mondrian CQR', 'Cov(all) (mean)']:.3f}`, `Cov(occ) = {cp.loc['H-LGBM-TAN Soft + Mondrian CQR', 'Cov(occ) (mean)']:.3f}`) avoid explosion.",
        f"- **Nuance on point accuracy (MASE vs. RMSSE):** Unlike legacy Car Parts, `H-LGBM-TAN (hard)` / `Hurdle-only` have slightly lower mean MASE (`{cp.loc['H-LGBM-TAN (hard)', 'MASE (mean)']:.3f} ± {cp.loc['H-LGBM-TAN (hard)', 'MASE (std)']:.3f}`) than `(soft)` / `(hybrid)` (`{cp.loc['H-LGBM-TAN (hybrid)', 'MASE (mean)']:.3f} ± {cp.loc['H-LGBM-TAN (hybrid)', 'MASE (std)']:.3f}`), though `(soft)` / `(hybrid)` have lower run-to-run variance and lower RMSSE (`{cp.loc['H-LGBM-TAN (hybrid)', 'RMSSE (mean)']:.3f}` vs. `{cp.loc['H-LGBM-TAN (hard)', 'RMSSE (mean)']:.3f}`, with `Plain Ens.` at `{cp.loc['Plain Ens.', 'RMSSE (mean)']:.3f}`), and the two-way bootstrap MASE CI crosses zero (see Section 4).",
        "",
        "## 2. M5 Stage 1 Gate Miss Rate (F2, 500 Series × 15 Runs)",
        "",
        f"- `theta = {m5_s1.loc['theta', 'formatted']}`, `val_missed_frac = {m5_s1.loc['val_missed_frac', 'formatted']}`, `test_missed_frac = {m5_s1.loc['test_missed_frac', 'formatted']}` (test recall `{m5_s1.loc['recall', 'formatted']}`, ROC AUC `{m5_s1.loc['roc_auc', 'formatted']}`, PR AUC `{m5_s1.loc['pr_auc', 'formatted']}`).",
        "",
        "## 3. TSB-Empirical Mixture vs. H-LGBM-TAN Mixture vs. Mixture on LGBM-QR (F5)",
        "",
        f"- **UCI:** TSB-empirical mixture SPL `{tsb.loc['uci', 'SPL (mean)']:.3f} ± {tsb.loc['uci', 'SPL (std)']:.3f}` vs. H-LGBM-TAN (mixture) `{uci.loc['H-LGBM-TAN (mixture)', 'SPL (mean)']:.3f} ± {uci.loc['H-LGBM-TAN (mixture)', 'SPL (std)']:.3f}` vs. Mixture on LGBM-QR `{mix_uci_qr['SPL'].mean():.3f} ± {mix_uci_qr['SPL'].std(ddof=0):.3f}`.",
        f"- **Car Parts (`rev3`):** TSB-empirical mixture SPL `{tsb.loc['carparts', 'SPL (mean)']:.3f} ± {tsb.loc['carparts', 'SPL (std)']:.3f}` vs. H-LGBM-TAN (mixture) `{cp.loc['H-LGBM-TAN (mixture)', 'SPL (mean)']:.3f} ± {cp.loc['H-LGBM-TAN (mixture)', 'SPL (std)']:.3f}` vs. Mixture on LGBM-QR `{mix_cp_qr['SPL'].mean():.3f} ± {mix_cp_qr['SPL'].std(ddof=0):.3f}`.",
        f"- **M5 (500 series):** TSB-empirical mixture SPL `{tsb.loc['m5', 'SPL (mean)']:.3f} ± {tsb.loc['m5', 'SPL (std)']:.3f}` (`MASE = {tsb.loc['m5', 'MASE (mean)']:.3f}`, `Cov(all) = {tsb.loc['m5', 'Cov(all) (mean)']:.3f}`, `Cov(occ) = {tsb.loc['m5', 'Cov(occ) (mean)']:.3f}`).",
        "",
        "## 4. Two-Way Bootstrap CIs (Runs × Series, 5,000 Resamples, Seed 0)",
        "",
    ]
    for _, r in boot[boot["method"] == "two_way_5000"].iterrows():
        excl = "excludes 0" if (r["ci_low"] > 0 or r["ci_high"] < 0) else "**includes 0**"
        lines.append(
            f"- `{r['dataset']}` `{r['comparison']}`: mean `{r['mean_diff']:+.4f}`, 95% CI `[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]` ({excl})"
        )
    lines.append("- Note: On Car Parts MASE (`Hurdle-only − Hybrid`), one-way CIs (series-only `[-0.0166, -0.0067]`, runs-only `[-0.0231, -0.0001]`) exclude 0, whereas the two-way `(runs × series)` CI `[-0.0246, +0.0007]` crosses 0; on UCI `SPL(Mixture − TSB-empirical mixture)` (`+0.0109`), all three CIs cross 0.")

    (REV3_DIR / "FINDINGS_rev3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    build_carparts_comparison()
    build_manuscript_tables()
    build_findings_rev3()
    print("Built all rev3 reports in results/rev3/: NUMBERS_CARPARTS_OLD_vs_NEW.md, TABLES_FOR_MANUSCRIPT.md, FINDINGS_rev3.md")


if __name__ == "__main__":
    main()
