#!/usr/bin/env python3
"""F2: Compute M5 Stage 1 gate miss rate and occurrence diagnostics (3 origins x 5 seeds)
using the exact load_m5_random_500 loader and fit_stage1_gate from H_LGBM_TAN_v4.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
OUT_DIR = REPO_ROOT / "results" / "rev3"
sys.path.insert(0, str(CODE_DIR))

import H_LGBM_TAN_v4 as P  # noqa: E402
from m5_run_500 import load_m5_random_500  # noqa: E402


def main():
    m5_dir = CODE_DIR / "m5_data"
    required = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
    for fn in required:
        if not (m5_dir / fn).exists():
            raise FileNotFoundError(f"Missing required M5 CSV: {m5_dir / fn}")

    t0 = time.perf_counter()
    print("[F2] Loading M5 (500 series, seed=42, ADI > 1.32)...")
    raw_df = load_m5_random_500(str(m5_dir))

    print("[F2] Building features & rolling-origin splits...")
    processed_df = P.build_features(raw_df, frequency="daily")
    processed_df.dropna(inplace=True)
    splits = P.rolling_origin_splits(
        processed_df,
        n_origins=P.CONFIG["n_origins"],
        test_horizon_days=P.CONFIG["test_horizon_days"],
        min_train_frac=P.CONFIG["train_frac_initial"],
    )
    feature_cols = P.get_feature_cols(processed_df)

    rows = []
    for oi, split in enumerate(splits):
        val_df = split["val"].sort_values(["series_id", "date"]).reset_index(drop=True)
        test_df = split["test"].sort_values(["series_id", "date"]).reset_index(drop=True)
        y_val = val_df["sales"].values
        y_test = test_df["sales"].values
        val_pos = y_val > 0
        test_pos = y_test > 0

        for seed in P.CONFIG["seeds"]:
            t_run = time.perf_counter()
            p_val, p_test, theta = P.fit_stage1_gate(
                split["train_inner"], val_df, test_df, feature_cols, seed=seed
            )
            gate_val = p_val >= theta
            gate_test = p_test >= theta

            val_missed = float((~gate_val & val_pos).sum() / max(int(val_pos.sum()), 1))
            test_missed = float((~gate_test & test_pos).sum() / max(int(test_pos.sum()), 1))

            tp = int((gate_test & test_pos).sum())
            fp = int((gate_test & ~test_pos).sum())
            tn = int((~gate_test & ~test_pos).sum())
            fn = int((~gate_test & test_pos).sum())
            recall = tp / max(tp + fn, 1)
            precision = tp / max(tp + fp, 1)
            specificity = tn / max(tn + fp, 1)
            roc_auc = float(roc_auc_score(test_pos.astype(int), p_test))
            pr_auc = float(average_precision_score(test_pos.astype(int), p_test))

            dt = time.perf_counter() - t_run
            print(
                f"  origin={oi} seed={seed}: theta={theta:.4f} val_missed={val_missed:.4f} "
                f"test_missed={test_missed:.4f} rec={recall:.3f} spec={specificity:.3f} "
                f"auc={roc_auc:.3f} ({dt:.1f}s)",
                flush=True,
            )
            rows.append({
                "origin": oi,
                "seed": seed,
                "origin_date": split["origin_date"],
                "n_val_pos": int(val_pos.sum()),
                "n_test_pos": int(test_pos.sum()),
                "theta": float(theta),
                "val_missed_frac": val_missed,
                "test_missed_frac": test_missed,
                "recall": float(recall),
                "precision": float(precision),
                "specificity": float(specificity),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_df = pd.DataFrame(rows)
    runs_path = OUT_DIR / "m5_stage1_missrate_runs.csv"
    runs_df.to_csv(runs_path, index=False)

    stat_cols = [
        "theta", "val_missed_frac", "test_missed_frac",
        "recall", "precision", "specificity", "roc_auc", "pr_auc",
        "n_val_pos", "n_test_pos",
    ]
    summ_rows = []
    for c in stat_cols:
        vals = runs_df[c].values.astype(float)
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=0))
        summ_rows.append({
            "metric": c,
            "mean": m,
            "std_ddof0": s,
            "formatted": f"{m:.3f} ± {s:.3f}",
            "n_runs": len(vals),
        })
    summ_df = pd.DataFrame(summ_rows)
    summ_path = OUT_DIR / "m5_stage1_missrate_summary.csv"
    summ_df.to_csv(summ_path, index=False)

    print(f"\nSaved {runs_path} ({len(runs_df)} rows)")
    print(f"Saved {summ_path}")
    print(summ_df.to_string(index=False))
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
