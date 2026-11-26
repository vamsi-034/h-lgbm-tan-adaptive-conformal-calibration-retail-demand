#!/usr/bin/env python3
"""Generate Phase 4 outputs from results/rev2/ and results/v1_submission/:
  - P2: results/rev2/table5b_timing.csv
  - P3: results/rev2/NUMBERS_OLD_vs_NEW.md
  - P4: results/rev2/FINDINGS.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V1_DIR = REPO_ROOT / "results" / "v1_submission"
REV2_DIR = REPO_ROOT / "results" / "rev2"


def build_table5b(datasets: list[str]) -> pd.DataFrame:
    timing_specs = [
        ("Stage 1 fit (occ + ensemble, s)", "t_stage1_fit", "mean_std"),
        ("Stage 1 predict (test, s)", "t_stage1_pred", "mean_std"),
        ("LGBM-QR fit (s)", "t_lgbmqr_fit", "mean_std"),
        ("LGBM-QR predict (test, s)", "t_lgbmqr_pred", "mean_std"),
        ("TAN fit (train_stage2, s)", "t_tan_fit", "mean_std"),
        ("TAN predict (val calibration, s)", "t_tan_val_pred", "mean_std"),
        ("TAN predict (test, s)", "t_tan_pred", "mean_std"),
        ("Calibration total (CQR/ACI/AgACI/Mondrian, s)", "t_calib", "mean_std"),
        ("Latency Stage 1 (ms / 1,000 forecasts)", "lat_stage1_ms", "mean_std"),
        ("Latency TAN (ms / 1,000 forecasts)", "lat_tan_ms", "mean_std"),
        ("Latency Full inference Stage1+TAN (ms / 1,000)", "lat_full_ms", "mean_std"),
        ("Peak CPU RAM RSS (MB)", "cpu_rss_mb", "mean_std_max"),
        ("Peak GPU VRAM (MB)", "gpu_vram_mb", "mean_std_max"),
        ("Hurdle-only total (s)", "t_hurdle_only", "mean_std"),
        ("Full-pipeline total (s)", "t_full_pipeline", "mean_std"),
        ("Ratio Full / Hurdle-only (x)", "ratio_full_vs_hurdle", "mean_std"),
    ]
    rows = []
    for ds in datasets:
        tf = REV2_DIR / f"{ds}_timing_runs.csv"
        if not tf.exists():
            continue
        df = pd.read_csv(tf)
        for label, col, mode in timing_specs:
            vals = df[col].dropna().values.astype(float)
            m = float(np.mean(vals))
            s = float(np.std(vals, ddof=0))
            mx = float(np.max(vals))
            fmt = f"{m:.2f} ± {s:.2f}" if m < 100 else f"{m:,.1f} ± {s:,.1f}"
            rows.append({
                "dataset": ds,
                "n_runs": len(vals),
                "metric": label,
                "column": col,
                "mean": m,
                "std_ddof0": s,
                "max": mx,
                "formatted_mean_std": fmt,
                "formatted_max": f"{mx:,.0f}" if "MB" in label else f"{mx:.2f}",
            })
    out = pd.DataFrame(rows)
    out.to_csv(REV2_DIR / "table5b_timing.csv", index=False)
    return out


def _fmt_ms(m, s, digits=3):
    if pd.isna(m):
        return "—"
    if pd.isna(s):
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def _is_large_diff(metric: str, old_m: float, new_m: float) -> bool:
    if pd.isna(old_m) or pd.isna(new_m):
        return False
    diff = abs(new_m - old_m)
    if metric in ("CRPS", "MIS"):
        return diff > 0.01 * max(abs(old_m), 1e-12)
    return diff > 0.005


def build_old_vs_new_report(datasets: list[str]) -> tuple[str, list[dict]]:
    lines = [
        "# Rev2 vs v1_submission — Numerical Comparison Report",
        "",
        "Means ± population standard deviation (`ddof = 0`). **Bold** marks differences where `|new − old| > 0.005` (or `> 1%` relative change for `CRPS` and `MIS`). Note: for `MIS`, v1 used `alpha_m = 0.10`, so the main comparison table pairs v1 `MIS` against rev2 `MIS_a010` (`alpha_m = 0.10`) to isolate pipeline reproducibility changes, while corrected `MIS (alpha_m = 0.20)` appears in the New Metrics tables.",
        "",
        "> **Scope note:** By author instruction, M5 (`m5_run_500.py`) was skipped in rev2 due to multi-hour runtime; this report covers **UCI Online Retail II** and **Car Parts** (15 runs each).",
        "",
    ]
    flagged_changes = []

    base_metrics = ["MASE", "RMSSE", "SPL", "CRPS", "MIS", "SPEC", "Cov(all)", "Cov(occ)", "Qn", "val_missed_frac"]

    for ds in datasets:
        v1_path = V1_DIR / f"{ds}_results.csv"
        r2_path = REV2_DIR / f"{ds}_results.csv"
        if not v1_path.exists() or not r2_path.exists():
            continue
        v1 = pd.read_csv(v1_path).set_index("Model")
        r2 = pd.read_csv(r2_path).set_index("Model")

        lines.append(f"## Dataset: `{ds}`")
        lines.append("")
        lines.append("### 1. Existing Models & Metrics (v1_submission vs rev2)")
        lines.append("")
        lines.append("| Model | Metric | Old (v1) | New (rev2) | Abs Diff (mean) | Rel Diff (%) |")
        lines.append("|---|---|---|---|---:|---:|")

        for model in v1.index:
            if model not in r2.index:
                continue
            for m in base_metrics:
                old_col_m, old_col_s = f"{m} (mean)", f"{m} (std)"
                new_m_key = "MIS_a010" if m == "MIS" else m
                new_col_m, new_col_s = f"{new_m_key} (mean)", f"{new_m_key} (std)"
                if old_col_m not in v1.columns or new_col_m not in r2.columns:
                    continue
                om = v1.loc[model, old_col_m]
                os_ = v1.loc[model, old_col_s] if old_col_s in v1.columns else np.nan
                nm = r2.loc[model, new_col_m]
                ns = r2.loc[model, new_col_s] if new_col_s in r2.columns else np.nan
                if pd.isna(om) and pd.isna(nm):
                    continue
                abs_d = abs(nm - om) if not (pd.isna(om) or pd.isna(nm)) else np.nan
                rel_d = (100.0 * abs_d / abs(om)) if (not pd.isna(abs_d) and om != 0) else np.nan
                bold = _is_large_diff(m, om, nm)
                old_str = _fmt_ms(om, os_)
                new_str = _fmt_ms(nm, ns)
                diff_str = f"{abs_d:.4f}" if not pd.isna(abs_d) else "—"
                rel_str = f"{rel_d:.2f}%" if not pd.isna(rel_d) else "—"
                if bold:
                    new_str = f"**{new_str}**"
                    diff_str = f"**{diff_str}**"
                    flagged_changes.append({
                        "dataset": ds, "model": model, "metric": m,
                        "old": om, "new": nm, "abs_diff": abs_d, "rel_pct": rel_d,
                    })
                m_lbl = "MIS (a=0.10)" if m == "MIS" else m
                lines.append(f"| {model} | {m_lbl} | {old_str} | {new_str} | {diff_str} | {rel_str} |")

        lines.append("")
        lines.append(f"### 2. New Metrics & Mondrian CQR Rows (`{ds}`)")
        lines.append("")
        lines.append("| Model | MIS (a=0.20) | MIS_a010 | SPL | CRPS | Cov(all) | Cov(occ) | Cov(tail) | Shortfall(tail) | n_tail |")
        lines.append("|---|---|---|---|---|---|---|---|---|---:|")
        for model in r2.index:
            has_prob = not pd.isna(r2.loc[model, "Cov(all) (mean)"])
            if not has_prob:
                continue
            nt = r2.loc[model, "n_tail (mean)"]
            nt_str = f"{nt:.1f}" if not pd.isna(nt) else "—"
            lines.append(
                f"| {model} | "
                f"{_fmt_ms(r2.loc[model, 'MIS (mean)'], r2.loc[model, 'MIS (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'MIS_a010 (mean)'], r2.loc[model, 'MIS_a010 (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'SPL (mean)'], r2.loc[model, 'SPL (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'CRPS (mean)'], r2.loc[model, 'CRPS (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Cov(all) (mean)'], r2.loc[model, 'Cov(all) (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Cov(occ) (mean)'], r2.loc[model, 'Cov(occ) (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Cov(tail) (mean)'], r2.loc[model, 'Cov(tail) (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Shortfall(tail) (mean)'], r2.loc[model, 'Shortfall(tail) (std)'])} | "
                f"{nt_str} |"
            )

        lines.append("")
        lines.append(f"### 3. Calibration Diagnostics (`{ds}`)")
        lines.append("")
        lines.append("| Model | Qn | Qn_g0 | Qn_g1 | val_missed_frac | test_missed_frac |")
        lines.append("|---|---|---|---|---|---|")
        for model in ["H-LGBM-TAN Hybrid + CQR", "H-LGBM-TAN Hybrid + Mondrian CQR", "H-LGBM-TAN Soft + Mondrian CQR"]:
            if model not in r2.index:
                continue
            lines.append(
                f"| {model} | "
                f"{_fmt_ms(r2.loc[model, 'Qn (mean)'], r2.loc[model, 'Qn (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Qn_g0 (mean)'], r2.loc[model, 'Qn_g0 (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'Qn_g1 (mean)'], r2.loc[model, 'Qn_g1 (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'val_missed_frac (mean)'], r2.loc[model, 'val_missed_frac (std)'])} | "
                f"{_fmt_ms(r2.loc[model, 'test_missed_frac (mean)'], r2.loc[model, 'test_missed_frac (std)'])} |"
            )
        lines.append("")

    report_text = "\n".join(lines)
    (REV2_DIR / "NUMBERS_OLD_vs_NEW.md").write_text(report_text, encoding="utf-8")
    return report_text, flagged_changes


def build_findings_summary(datasets: list[str], flagged_changes: list[dict]):
    boot_path = REV2_DIR / "bootstrap_cluster.csv"
    boot_df = pd.read_csv(boot_path) if boot_path.exists() else pd.DataFrame()

    lines = [
        "# Revision 2 — Key Factual Findings Summary",
        "",
        "*Note: Evaluated on **UCI Online Retail II** and **Car Parts** (15 runs each). M5 was skipped by author instruction, so M5 rev2/new metrics are not included.*",
        "",
    ]

    # 1. Mondrian stability & coverage vs Hybrid+CQR and Mixture
    lines.append("## 1. Mondrian CQR Stability and Coverage vs. Hybrid + CQR and Mixture")
    lines.append("")
    lines.append("| Dataset | Model | SPL | Cov(all) | Cov(occ) |")
    lines.append("|---|---|---:|---:|---:|")
    for ds in datasets:
        p = REV2_DIR / f"{ds}_results.csv"
        if not p.exists():
            continue
        r2 = pd.read_csv(p).set_index("Model")
        for m in ["H-LGBM-TAN Hybrid + CQR", "H-LGBM-TAN Hybrid + Mondrian CQR",
                  "H-LGBM-TAN Soft + Mondrian CQR", "H-LGBM-TAN (mixture)"]:
            if m in r2.index:
                lines.append(
                    f"| {ds} | {m} | "
                    f"{_fmt_ms(r2.loc[m, 'SPL (mean)'], r2.loc[m, 'SPL (std)'])} | "
                    f"{_fmt_ms(r2.loc[m, 'Cov(all) (mean)'], r2.loc[m, 'Cov(all) (std)'])} | "
                    f"{_fmt_ms(r2.loc[m, 'Cov(occ) (mean)'], r2.loc[m, 'Cov(occ) (std)'])} |"
                )

    # 2. Val vs test miss rate + M5 Qn / val_missed_frac
    lines.append("")
    lines.append("## 2. Gate Miss Rates (Validation vs. Test) and Hybrid + CQR Calibration Factor (Qn)")
    lines.append("")
    lines.append("| Dataset | val_missed_frac | test_missed_frac | Hybrid + CQR Qn |")
    lines.append("|---|---:|---:|---:|")
    for ds in datasets:
        p = REV2_DIR / f"{ds}_results.csv"
        if not p.exists():
            continue
        r2 = pd.read_csv(p).set_index("Model")
        m = "H-LGBM-TAN Hybrid + CQR"
        if m in r2.index:
            lines.append(
                f"| {ds} | "
                f"{_fmt_ms(r2.loc[m, 'val_missed_frac (mean)'], r2.loc[m, 'val_missed_frac (std)'])} | "
                f"{_fmt_ms(r2.loc[m, 'test_missed_frac (mean)'], r2.loc[m, 'test_missed_frac (std)'])} | "
                f"{_fmt_ms(r2.loc[m, 'Qn (mean)'], r2.loc[m, 'Qn (std)'])} |"
            )

    # 3. Tail coverage and shortfall
    lines.append("")
    lines.append("## 3. Upper-Tail Coverage and Shortfall (y_true > 90th positive training quantile)")
    lines.append("")
    lines.append("| Dataset | Model | Cov(tail) | Shortfall(tail) |")
    lines.append("|---|---|---:|---:|")
    for ds in datasets:
        p = REV2_DIR / f"{ds}_results.csv"
        if not p.exists():
            continue
        r2 = pd.read_csv(p).set_index("Model")
        for m in ["H-LGBM-TAN (mixture)", "H-LGBM-TAN + ACI", "H-LGBM-TAN (hybrid)"]:
            if m in r2.index:
                lines.append(
                    f"| {ds} | {m} | "
                    f"{_fmt_ms(r2.loc[m, 'Cov(tail) (mean)'], r2.loc[m, 'Cov(tail) (std)'])} | "
                    f"{_fmt_ms(r2.loc[m, 'Shortfall(tail) (mean)'], r2.loc[m, 'Shortfall(tail) (std)'])} |"
                )

    # 4. Cluster bootstrap vs i.i.d. bootstrap
    lines.append("")
    lines.append("## 4. Clustered Series-Level Bootstrap vs. i.i.d. Run-Level Bootstrap (95% CI)")
    lines.append("")
    if not boot_df.empty:
        lines.append("| Dataset | Comparison | Method | Mean Diff | 95% CI |")
        lines.append("|---|---|---|---:|---:|")
        for _, r in boot_df.iterrows():
            lines.append(
                f"| {r['dataset']} | {r['comparison']} | {r['method']} | "
                f"{r['mean_diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |"
            )

    # 5. Bold threshold changes
    lines.append("")
    lines.append("## 5. Changes Exceeding Threshold vs. v1_submission (>0.005 or >1% for CRPS/MIS)")
    lines.append("")
    if not flagged_changes:
        lines.append("None.")
    else:
        lines.append("| Dataset | Model | Metric | Old (v1) | New (rev2) | Abs Diff | Rel (%) |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for fc in flagged_changes:
            lines.append(
                f"| {fc['dataset']} | {fc['model']} | {fc['metric']} | "
                f"{fc['old']:.4f} | {fc['new']:.4f} | {fc['abs_diff']:.4f} | {fc['rel_pct']:.2f}% |"
            )

    (REV2_DIR / "FINDINGS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["uci", "carparts", "m5"])
    args = ap.parse_args()

    t5b = build_table5b(args.datasets)
    print(f"Built table5b_timing.csv ({len(t5b)} rows)")
    _, flagged = build_old_vs_new_report(args.datasets)
    print(f"Built NUMBERS_OLD_vs_NEW.md ({len(flagged)} threshold-exceeding entries)")
    build_findings_summary(args.datasets, flagged)
    print("Built FINDINGS.md")


if __name__ == "__main__":
    main()
