#!/usr/bin/env python3
"""
mixture_on_lgbm_qr.py
Applies Mixture coupling (the same coupled_output_mixture used for the TAN) to the
Hurdle-LGBM-QR quantiles, with NO TAN training. It reproduces the Stage 1 and
Hurdle-LGBM-QR steps of run_single_split exactly (same splits, seeds, features).

Run from the folder that contains H_LGBM_TAN_v4.py, for example:
  python mixture_on_lgbm_qr.py --dataset carparts --csv-path ../data/carparts_snyder1046.csv
  python mixture_on_lgbm_qr.py --dataset uci
  python mixture_on_lgbm_qr.py --dataset m5 --m5-dir /path/to/m5

Outputs: <outdir>/mixture_on_lgbm_qr_<dataset>_runs.csv (one row per origin x seed) and a
printed mean +/- std table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import H_LGBM_TAN_v4 as P  # noqa: E402
REPO_ROOT = Path(__file__).resolve().parent.parent


def std0(s):
    return s.std(ddof=0)


def metrics(y_true, q10, q50, q90, y_train_full):
    cov = P.stratified_coverage(y_true, q10, q90)
    return {
        "SPL": P.scaled_pinball_loss(y_true, q10, q50, q90, y_train_full),
        "CRPS": P.compute_crps(y_true, q10, q50, q90),
        "Cov(all)": cov["overall"],
        "Cov(occ)": cov["occurrence"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uci", choices=["uci", "m5", "carparts", "csv"])
    ap.add_argument("--csv-path", default=None)
    ap.add_argument("--m5-dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n-origins", type=int, default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    seeds = args.seeds or P.CONFIG["seeds"]
    n_origins = args.n_origins or P.CONFIG["n_origins"]

    kw = {}
    if args.csv_path:
        kw["csv_path"] = args.csv_path
    elif args.dataset == "carparts":
        kw["csv_path"] = "../data/carparts_snyder1046.csv" if Path("../data/carparts_snyder1046.csv").exists() else str(REPO_ROOT / "data" / "carparts_snyder1046.csv")
        kw["min_zero_frac"] = None
    if args.m5_dir:
        kw["m5_dir"] = args.m5_dir

    raw_df = P.load_data(dataset=args.dataset, seed=seeds[0], **kw)
    freq = "monthly" if args.dataset == "carparts" else "daily"
    processed_df = P.build_features(raw_df, frequency=freq)
    processed_df.dropna(inplace=True)

    horizon = 6 if args.dataset == "carparts" else P.CONFIG["test_horizon_days"]
    splits = P.rolling_origin_splits(
        processed_df,
        n_origins=n_origins,
        test_horizon_days=horizon,
        min_train_frac=P.CONFIG["train_frac_initial"],
    )
    feature_cols = P.get_feature_cols(processed_df)

    rows = []
    for oi, split in enumerate(splits):
        train_inner = split["train_inner"]
        train_full = split["train_full"]
        val_df = split["val"].sort_values(["series_id", "date"]).reset_index(drop=True)
        test_df = split["test"].sort_values(["series_id", "date"]).reset_index(drop=True)

        X_tr, y_tr = train_inner[feature_cols], train_inner["sales"]
        X_val, y_val = val_df[feature_cols], val_df["sales"]
        X_test = test_df[feature_cols]
        y_true = test_df["sales"].values
        y_train_full = train_full["sales"].values

        for seed in seeds:
            print(f"--- origin {oi + 1}/{len(splits)}, seed {seed} ---", flush=True)

            # Stage 1 (identical to run_single_split)
            occ_model = P.train_occurrence_classifier(X_tr, (y_tr > 0).astype(int), seed=seed)
            p_val = P.predict_occurrence_prob(occ_model, X_val)
            theta = P.optimize_threshold((y_val.values > 0).astype(int), p_val, method="youden")
            p_test = P.predict_occurrence_prob(occ_model, X_test)
            lgb_m, xgb_m = P.train_plain_ensemble(X_tr, y_tr, seed=seed)
            w = P.tune_ensemble_weight(lgb_m, xgb_m, X_val, y_val)
            plain_preds = P.predict_plain_ensemble(lgb_m, xgb_m, X_test, weight_lgb=w)
            gate_test = (p_test >= theta).astype(float)

            # Hurdle-LGBM-QR (identical to run_single_split)
            pos = y_tr.values > 0
            qr_models = P.train_lgbm_qr(X_tr[pos], y_tr[pos], seed=seed)
            q_raw = P.predict_lgbm_qr(qr_models, X_test)  # (n, 3), clipped at 0, may cross

            hq = metrics(y_true, gate_test * q_raw[:, 0], gate_test * q_raw[:, 1],
                         gate_test * q_raw[:, 2], y_train_full)
            rows.append({"origin": oi, "seed": seed, "model": "Hurdle-LGBM-QR (hard gate)", **hq})

            # Mixture coupling on the LightGBM quantiles. Quantiles are sorted per row first,
            # as predict_stage2 does for the TAN, so that interpolation is monotone.
            q_sorted = np.sort(q_raw, axis=1)
            _, m10, m50, m90, _ = P.coupled_output_mixture(
                p_test, q_sorted, plain_preds, tau=(0.10, 0.50, 0.90)
            )
            mq = metrics(y_true, m10, m50, m90, y_train_full)
            rows.append({"origin": oi, "seed": seed, "model": "Mixture on LGBM-QR", **mq})

    out = pd.DataFrame(rows)
    out_dir = Path(args.outdir) if args.outdir else (REPO_ROOT / "results" / "rev3")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mixture_on_lgbm_qr_{args.dataset}_runs.csv"
    out.to_csv(out_path, index=False)

    # std uses ddof=0 to match the "(std)" columns of results_summary.csv
    summ = out.groupby("model")[["SPL", "CRPS", "Cov(all)", "Cov(occ)"]].agg(["mean", std0])
    pd.set_option("display.width", 200)
    print("\n" + summ.round(3).to_string())
    print(f"\nSaved {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
