#!/usr/bin/env python3
"""Clustered series-level bootstrap (and i.i.d. 15-run comparison) over rev2 per-run predictions.

Outputs results/rev2/bootstrap_cluster.csv with columns:
dataset, comparison, mean_diff, ci_low, ci_high, method
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REV2_DIR = REPO_ROOT / "results" / "rev2"
PRED_DIR = REV2_DIR / "predictions"
META_DIR = REV2_DIR / "run_meta"


def _pinball_sum(y: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> np.ndarray:
    """Per-row average pinball loss across tau = (0.10, 0.50, 0.90)."""
    total = np.zeros_like(y, dtype=float)
    for q, pred in [(0.10, q10), (0.50, q50), (0.90, q90)]:
        err = y - pred
        total += np.maximum(q * err, (q - 1.0) * err)
    return total / 3.0


def bootstrap_dataset(dataset: str, n_resamples: int = 5000, seed: int = 0) -> list[dict]:
    meta_files = sorted(META_DIR.glob(f"{dataset}_o*_s*.json"))
    if not meta_files:
        return []

    runs = []
    series_order = None
    for mf in meta_files:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        stem = mf.stem
        pf = PRED_DIR / f"{stem}.csv.gz"
        if not pf.exists():
            continue
        df = pd.read_csv(pf)
        y = df["y"].values.astype(float)
        S1 = float(meta["S1"])

        work = pd.DataFrame({
            "series_id": df["series_id"].astype(str).values,
            "abs_hard": np.abs(y - df["point_hard"].values.astype(float)),
            "abs_hybrid": np.abs(y - df["point_hybrid"].values.astype(float)),
            "pl_hybrid": _pinball_sum(y, df["q10_hybrid"].values, df["q50_hybrid"].values, df["q90_hybrid"].values),
            "pl_mixture": _pinball_sum(y, df["q10_mixture"].values, df["q50_mixture"].values, df["q90_mixture"].values),
            "pl_soft_aci": _pinball_sum(y, df["q10_soft_aci"].values, df["q50_soft_aci"].values, df["q90_soft_aci"].values),
            "n_rows": np.ones(len(df), dtype=float),
        })
        grp = work.groupby("series_id", sort=True).sum()
        if series_order is None:
            series_order = grp.index.values
        else:
            grp = grp.reindex(series_order).fillna(0.0)
        runs.append((S1, grp))

    n_runs = len(runs)
    n_series = len(series_order)

    # Shape: (n_runs, n_series)
    s1_arr = np.array([r[0] for r in runs], dtype=float)
    n_mat = np.stack([r[1]["n_rows"].values for r in runs], axis=0)
    abs_hard_mat = np.stack([r[1]["abs_hard"].values for r in runs], axis=0)
    abs_hyb_mat = np.stack([r[1]["abs_hybrid"].values for r in runs], axis=0)
    pl_hyb_mat = np.stack([r[1]["pl_hybrid"].values for r in runs], axis=0)
    pl_mix_mat = np.stack([r[1]["pl_mixture"].values for r in runs], axis=0)
    pl_saci_mat = np.stack([r[1]["pl_soft_aci"].values for r in runs], axis=0)

    def _run_stat(mat_a, mat_b, counts):
        num_diff = (mat_a - mat_b) @ counts
        den = n_mat @ counts
        per_run = (num_diff / den) / s1_arr
        return float(np.mean(per_run)), per_run

    ones = np.ones(n_series, dtype=float)
    comparisons = [
        ("MASE(Hurdle-only) - MASE(Hybrid)", abs_hard_mat, abs_hyb_mat),
        ("SPL(Mixture) - SPL(Hybrid)", pl_mix_mat, pl_hyb_mat),
        ("SPL(Mixture) - SPL(Soft + ACI)", pl_mix_mat, pl_saci_mat),
    ]

    rng_cluster = np.random.default_rng(seed)
    boot_indices = rng_cluster.integers(0, n_series, size=(n_resamples, n_series))

    out_rows = []
    for comp_name, mat_a, mat_b in comparisons:
        point_diff, run_diffs = _run_stat(mat_a, mat_b, ones)

        # 1. Clustered series-level bootstrap
        boot_vals = np.empty(n_resamples, dtype=float)
        for b in range(n_resamples):
            counts = np.bincount(boot_indices[b], minlength=n_series).astype(float)
            boot_vals[b], _ = _run_stat(mat_a, mat_b, counts)
        ci_lo_c, ci_hi_c = np.percentile(boot_vals, [2.5, 97.5])
        out_rows.append({
            "dataset": dataset,
            "comparison": comp_name,
            "mean_diff": point_diff,
            "ci_low": float(ci_lo_c),
            "ci_high": float(ci_hi_c),
            "method": "cluster_series_5000",
        })

        # 2. Old i.i.d. 15-run bootstrap (percentile, 5000 resamples, seed=0)
        rng_iid = np.random.default_rng(seed)
        iid_idx = rng_iid.integers(0, n_runs, size=(n_resamples, n_runs))
        iid_vals = run_diffs[iid_idx].mean(axis=1)
        ci_lo_i, ci_hi_i = np.percentile(iid_vals, [2.5, 97.5])
        out_rows.append({
            "dataset": dataset,
            "comparison": comp_name,
            "mean_diff": point_diff,
            "ci_low": float(ci_lo_i),
            "ci_high": float(ci_hi_i),
            "method": f"iid_{n_runs}runs_5000",
        })

    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["uci", "carparts", "m5"])
    ap.add_argument("--n-resamples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    all_rows = []
    for ds in args.datasets:
        all_rows.extend(bootstrap_dataset(ds, n_resamples=args.n_resamples, seed=args.seed))

    out_df = pd.DataFrame(all_rows)
    out_path = REV2_DIR / "bootstrap_cluster.csv"
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved {out_path} ({len(out_df)} rows)")


if __name__ == "__main__":
    main()
