#!/usr/bin/env python3
"""F3: Two-way (runs x series) and one-way (runs-only, series-only) bootstrap
over UCI (rev2) and Car Parts (rev3) predictions + TSB-empirical mixture outputs.

Outputs results/rev3/bootstrap_two_way.csv with columns:
dataset, comparison, method, mean_diff, ci_low, ci_high
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REV2_DIR = REPO_ROOT / "results" / "rev2"
REV3_DIR = REPO_ROOT / "results" / "rev3"


def _pinball_sum(y: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> np.ndarray:
    total = np.zeros_like(y, dtype=float)
    for q, pred in [(0.10, q10), (0.50, q50), (0.90, q90)]:
        err = y - pred
        total += np.maximum(q * err, (q - 1.0) * err)
    return total / 3.0


def _dataset_base_dir(dataset: str) -> Path:
    if dataset == "uci":
        return REV2_DIR
    if dataset == "carparts":
        return REV3_DIR
    raise ValueError(f"Unsupported dataset: {dataset}")


def bootstrap_dataset(dataset: str, n_resamples: int = 5000, seed: int = 0) -> list[dict]:
    base_dir = _dataset_base_dir(dataset)
    pred_dir = base_dir / "predictions"
    meta_dir = base_dir / "run_meta"
    tsb_dir = REV3_DIR / "predictions_tsbmix"

    meta_files = sorted(meta_dir.glob(f"{dataset}_o*_s*.json"))
    if not meta_files:
        print(f"[bootstrap] No run_meta files found for {dataset} in {meta_dir}; skipping.")
        return []

    tsb_by_origin = {}
    for oi in range(3):
        tp = tsb_dir / f"{dataset}_o{oi}.csv.gz"
        if tp.exists():
            tdf = pd.read_csv(tp)
            tdf["series_id"] = tdf["series_id"].astype(str)
            tdf["date"] = tdf["date"].astype(str)
            tsb_by_origin[oi] = tdf

    runs_main = []
    runs_tsb_cmp = []
    series_order = None

    for mf in meta_files:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        pf = pred_dir / f"{mf.stem}.csv.gz"
        if not pf.exists():
            continue
        df = pd.read_csv(pf)
        df["series_id"] = df["series_id"].astype(str)
        df["date"] = df["date"].astype(str)
        y = df["y"].values.astype(float)
        S1 = float(meta["S1"])
        oi = int(meta["origin"])

        work = pd.DataFrame({
            "series_id": df["series_id"].values,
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
        runs_main.append((S1, grp))

        if oi in tsb_by_origin:
            merged = df[["series_id", "date", "y", "q10_mixture", "q50_mixture", "q90_mixture"]].merge(
                tsb_by_origin[oi][["series_id", "date", "q10", "q50", "q90"]],
                on=["series_id", "date"],
                how="inner",
            )
            ym = merged["y"].values.astype(float)
            w_cmp = pd.DataFrame({
                "series_id": merged["series_id"].values,
                "pl_mixture": _pinball_sum(ym, merged["q10_mixture"].values, merged["q50_mixture"].values, merged["q90_mixture"].values),
                "pl_tsbmix": _pinball_sum(ym, merged["q10"].values, merged["q50"].values, merged["q90"].values),
                "n_rows": np.ones(len(merged), dtype=float),
            }).groupby("series_id", sort=True).sum().reindex(series_order).fillna(0.0)
            runs_tsb_cmp.append((S1, w_cmp))

    n_runs = len(runs_main)
    n_series = len(series_order)

    def _to_mats(run_list, col_a, col_b):
        s1 = np.array([r[0] for r in run_list], dtype=float)
        nm = np.stack([r[1]["n_rows"].values for r in run_list], axis=0)
        ma = np.stack([r[1][col_a].values for r in run_list], axis=0)
        mb = np.stack([r[1][col_b].values for r in run_list], axis=0)
        return s1, nm, ma, mb

    comp_specs = [
        ("MASE(Hurdle-only) - MASE(Hybrid)", runs_main, "abs_hard", "abs_hybrid"),
        ("SPL(Mixture) - SPL(Hybrid)", runs_main, "pl_mixture", "pl_hybrid"),
        ("SPL(Mixture) - SPL(Soft + ACI)", runs_main, "pl_mixture", "pl_soft_aci"),
    ]
    if len(runs_tsb_cmp) == n_runs:
        comp_specs.append(
            ("SPL(Mixture) - SPL(TSB-empirical mixture)", runs_tsb_cmp, "pl_mixture", "pl_tsbmix")
        )

    rng = np.random.default_rng(seed)
    series_draws = rng.integers(0, n_series, size=(n_resamples, n_series))
    run_draws = rng.integers(0, n_runs, size=(n_resamples, n_runs))
    ones_series = np.ones(n_series, dtype=float)

    out_rows = []
    for comp_name, run_list, col_a, col_b in comp_specs:
        s1_arr, n_mat, mat_a, mat_b = _to_mats(run_list, col_a, col_b)
        diff_mat = mat_a - mat_b  # shape (n_runs, n_series)

        orig_run_diffs = ((diff_mat @ ones_series) / (n_mat @ ones_series)) / s1_arr
        point_diff = float(np.mean(orig_run_diffs))

        two_way_vals = np.empty(n_resamples, dtype=float)
        series_only_vals = np.empty(n_resamples, dtype=float)
        runs_only_vals = np.empty(n_resamples, dtype=float)

        for b in range(n_resamples):
            c = np.bincount(series_draws[b], minlength=n_series).astype(float)
            per_run = ((diff_mat @ c) / (n_mat @ c)) / s1_arr
            r_idx = run_draws[b]

            two_way_vals[b] = float(np.mean(per_run[r_idx]))
            series_only_vals[b] = float(np.mean(per_run))
            runs_only_vals[b] = float(np.mean(orig_run_diffs[r_idx]))

        for method_name, arr in [
            ("two_way_5000", two_way_vals),
            ("series_only_5000", series_only_vals),
            ("runs_only_5000", runs_only_vals),
        ]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            out_rows.append({
                "dataset": dataset,
                "comparison": comp_name,
                "method": method_name,
                "mean_diff": point_diff,
                "ci_low": float(lo),
                "ci_high": float(hi),
            })

    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["uci", "carparts"])
    ap.add_argument("--n-resamples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    REV3_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for ds in args.datasets:
        all_rows.extend(bootstrap_dataset(ds, n_resamples=args.n_resamples, seed=args.seed))

    out_df = pd.DataFrame(all_rows)
    out_path = REV3_DIR / "bootstrap_two_way.csv"
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved {out_path} ({len(out_df)} rows)")


if __name__ == "__main__":
    main()
