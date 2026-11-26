#!/usr/bin/env python3
"""F5: TSB-empirical mixture baseline (no ML) across UCI, Car Parts (Snyder 1,046),
and M5 (500 intermittent series). Deterministic: 1 evaluation per rolling origin.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
OUT_DIR = REPO_ROOT / "results" / "rev3"
PRED_DIR = OUT_DIR / "predictions_tsbmix"
sys.path.insert(0, str(CODE_DIR))

import H_LGBM_TAN_v4 as P  # noqa: E402
from m5_run_500 import load_m5_random_500  # noqa: E402


def tsb_components_aligned(full_hist: pd.DataFrame, test_df: pd.DataFrame,
                             alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute walk-forward TSB (forecast, p_arr, q_arr) aligned to sorted test_df rows."""
    full_sorted = full_hist.sort_values(["series_id", "date"]).reset_index(drop=True)
    p_map, q_map, f_map = {}, {}, {}
    for sid, g in full_sorted.groupby("series_id", sort=False):
        vals = g["sales"].values
        fc, p_arr, q_arr = P._tsb_walk_forward_components(vals, alpha=alpha, beta=beta)
        for dt, f_v, p_v, q_v in zip(g["date"].values, fc, p_arr, q_arr):
            key = (sid, dt)
            f_map[key] = f_v
            p_map[key] = p_v
            q_map[key] = q_v

    keys = list(zip(test_df["series_id"].values, test_df["date"].values))
    fc_out = np.array([f_map.get(k, 0.0) for k in keys], dtype=float)
    p_out = np.array([p_map.get(k, 0.0) for k in keys], dtype=float)
    q_out = np.array([q_map.get(k, 0.0) for k in keys], dtype=float)
    return fc_out, p_out, q_out


def load_dataset_raw(dataset: str) -> pd.DataFrame:
    if dataset == "uci":
        return P.load_data(dataset="uci", seed=42, cache_dir=str(REPO_ROOT / "data"))
    if dataset == "carparts":
        return P.load_data(
            dataset="carparts",
            seed=42,
            csv_path=str(REPO_ROOT / "data" / "carparts_snyder1046.csv"),
            min_zero_frac=None,
        )
    if dataset == "m5":
        m5_dir = CODE_DIR / "m5_data"
        return load_m5_random_500(str(m5_dir))
    raise ValueError(f"Unsupported dataset: {dataset}")


def run_dataset(dataset: str, save_preds: bool = True) -> list[dict]:
    t_ds = time.perf_counter()
    print(f"\n=== TSB-Empirical Mixture Baseline: {dataset} ===")
    raw_df = load_dataset_raw(dataset)
    freq = "monthly" if dataset == "carparts" else "daily"
    processed_df = P.build_features(raw_df, frequency=freq)
    processed_df.dropna(inplace=True)

    horizon = 6 if dataset == "carparts" else P.CONFIG["test_horizon_days"]
    splits = P.rolling_origin_splits(
        processed_df,
        n_origins=P.CONFIG["n_origins"],
        test_horizon_days=horizon,
        min_train_frac=P.CONFIG["train_frac_initial"],
    )

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for oi, split in enumerate(splits):
        t_o = time.perf_counter()
        train_full = split["train_full"]
        val_df = split["val"].sort_values(["series_id", "date"]).reset_index(drop=True)
        test_df = split["test"].sort_values(["series_id", "date"]).reset_index(drop=True)

        y_train_full = train_full["sales"].values
        y_true = test_df["sales"].values
        y_pos_train = y_train_full[y_train_full > 0]
        y_tail = float(np.quantile(y_pos_train, 0.90)) if len(y_pos_train) > 0 else 0.0
        pooled_q = np.quantile(y_pos_train, [0.10, 0.50, 0.90])

        # Tune TSB (alpha, beta) on val_df identically to main pipeline
        tsb_params = P.tune_baseline_alpha(train_full, val_df, method="tsb")
        alpha, beta = float(tsb_params["alpha"]), float(tsb_params["beta"])

        full_hist = processed_df[processed_df["date"] <= test_df["date"].max()]
        fc_test, p_hat, q_est = tsb_components_aligned(full_hist, test_df, alpha=alpha, beta=beta)
        assert np.allclose(fc_test, p_hat * q_est, atol=1e-12), "TSB p*q mismatch!"

        # Empirical positive-demand quantiles from training window only (before origin)
        pos_train_df = train_full[train_full["sales"] > 0]
        series_q_map = {}
        for sid, g in pos_train_df.groupby("series_id", sort=False):
            vals = g["sales"].values
            if len(vals) >= 3:
                series_q_map[sid] = np.quantile(vals, [0.10, 0.50, 0.90])

        test_sids = test_df["series_id"].values
        uniq_sids = pd.unique(test_sids)
        n_fallback_series = sum(1 for s in uniq_sids if s not in series_q_map)
        n_fallback_rows = sum(1 for s in test_sids if s not in series_q_map)
        q_preds = np.vstack([series_q_map.get(s, pooled_q) for s in test_sids])

        point_mix, q10_mix, q50_mix, q90_mix, _ = P.coupled_output_mixture(
            p_hat, q_preds, q_est, tau=(0.10, 0.50, 0.90)
        )
        assert np.allclose(point_mix, fc_test, atol=1e-12)

        cov = P.stratified_coverage(y_true, q10_mix, q90_mix)
        tm = P.tail_metrics(y_true, q10_mix, q90_mix, y_tail)

        row = {
            "dataset": dataset,
            "origin": oi,
            "origin_date": split["origin_date"],
            "alpha": alpha,
            "beta": beta,
            "n_series": int(len(uniq_sids)),
            "n_test": int(len(test_df)),
            "n_fallback_series": int(n_fallback_series),
            "n_fallback_rows": int(n_fallback_rows),
            "S1": float(np.mean(np.abs(np.diff(y_train_full)))),
            "S2": float(np.mean(np.diff(y_train_full) ** 2)),
            "y_tail": y_tail,
            "MASE": float(P.compute_mase(y_true, point_mix, y_train_full)),
            "RMSSE": float(P.compute_rmsse(y_true, point_mix, y_train_full)),
            "SPL": float(P.scaled_pinball_loss(y_true, q10_mix, q50_mix, q90_mix, y_train_full)),
            "CRPS": float(P.compute_crps(y_true, q10_mix, q50_mix, q90_mix)),
            "MIS": float(P.compute_mis(y_true, q10_mix, q90_mix)),
            "MIS_a010": float(P.compute_mis(y_true, q10_mix, q90_mix, alpha=0.10)),
            "Cov(all)": float(cov["overall"]),
            "Cov(occ)": float(cov["occurrence"]),
            **tm,
        }
        rows.append(row)
        print(
            f"  origin={oi} ({split['origin_date']}): a={alpha} b={beta} "
            f"fallback_series={n_fallback_series}/{len(uniq_sids)} ({n_fallback_rows} rows) | "
            f"MASE={row['MASE']:.3f} SPL={row['SPL']:.3f} CRPS={row['CRPS']:.3f} "
            f"MIS={row['MIS']:.2f} Cov(all)={row['Cov(all)']:.3f} Cov(occ)={row['Cov(occ)']:.3f} "
            f"Cov(tail)={row['Cov(tail)']:.3f} ({time.perf_counter()-t_o:.1f}s)",
            flush=True,
        )

        if save_preds:
            pdf = pd.DataFrame({
                "series_id": test_df["series_id"].values,
                "date": pd.to_datetime(test_df["date"]).dt.strftime("%Y-%m-%d").values,
                "y": y_true,
                "p_hat": p_hat,
                "q10": q10_mix,
                "q50": q50_mix,
                "q90": q90_mix,
                "point": point_mix,
            })
            pdf.to_csv(PRED_DIR / f"{dataset}_o{oi}.csv.gz", index=False, compression="gzip")

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(OUT_DIR / f"tsb_mixture_{dataset}_runs.csv", index=False)
    print(f"Finished {dataset} in {time.perf_counter() - t_ds:.1f}s")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["uci", "carparts", "m5"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []
    for ds in args.datasets:
        all_runs.extend(run_dataset(ds))

    df_all = pd.DataFrame(all_runs)
    metric_cols = [
        "MASE", "RMSSE", "SPL", "CRPS", "MIS", "MIS_a010",
        "Cov(all)", "Cov(occ)", "Cov(tail)", "Shortfall(tail)", "n_tail",
        "n_fallback_series", "n_fallback_rows",
    ]
    summary_rows = []
    for ds in args.datasets:
        sub = df_all[df_all["dataset"] == ds]
        if sub.empty:
            continue
        r = {
            "dataset": ds,
            "n_origins": len(sub),
            "note": "deterministic_3_origins_ddof0",
        }
        for m in metric_cols:
            vals = sub[m].dropna().values.astype(float)
            r[f"{m} (mean)"] = float(np.mean(vals))
            r[f"{m} (std)"] = float(np.std(vals, ddof=0))
        summary_rows.append(r)

    summ_df = pd.DataFrame(summary_rows)
    summ_path = OUT_DIR / "tsb_mixture_summary.csv"
    summ_df.to_csv(summ_path, index=False)
    print(f"\nSaved {summ_path} (mean ± population sd over 3 deterministic origins):")
    print(summ_df[["dataset", "n_origins", "MASE (mean)", "SPL (mean)", "CRPS (mean)", "MIS (mean)", "Cov(all) (mean)", "Cov(occ) (mean)", "Cov(tail) (mean)"]].to_string(index=False))


if __name__ == "__main__":
    main()
