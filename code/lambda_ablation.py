import argparse
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from H_LGBM_TAN_v4 import (
    load_data, build_features, rolling_origin_splits, train_stage2, predict_stage2,
    scaled_pinball_loss, CONFIG
)

def run_ablation(dataset="uci", seeds=(42, 43, 44, 45, 46), n_origins=3, csv_path=None):
    print(f"Running Lambda Ablation on {dataset} data (seeds {seeds}, {n_origins} origins)...")
    kw = {}
    if dataset == "carparts":
        kw["csv_path"] = csv_path or ("../data/carparts.csv" if Path("../data/carparts.csv").exists() else "carparts.csv")
    elif dataset == "uci":
        if Path("../data/uci_online_retail_processed.csv").exists():
            kw["cache_dir"] = "../data"

    df = load_data(dataset=dataset, seed=seeds[0], **kw)
    freq = "monthly" if dataset == "carparts" else "daily"
    processed_df = build_features(df, frequency=freq)
    processed_df.dropna(inplace=True)
    
    horizon = 6 if dataset == "carparts" else CONFIG["test_horizon_days"]
    seq_len = 12 if dataset == "carparts" else 28
    splits = rolling_origin_splits(processed_df, n_origins=n_origins, test_horizon_days=horizon)
    
    lambdas = [0.1, 0.5, 0.9]
    all_rows = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    for origin_idx, split_dict in enumerate(splits):
        train_inner = split_dict["train_inner"]
        train_full = split_dict["train_full"]
        val = split_dict["val"]
        test = split_dict["test"]
        y_true = test["sales"].values
        y_train_full = train_full["sales"].values

        for seed in seeds:
            for lam in lambdas:
                print(f"--- Origin {origin_idx+1}/{n_origins}, Seed {seed}, Lambda={lam} ---")
                model = train_stage2(
                    train_df=train_inner,
                    val_df=val,
                    seed=seed,
                    max_epochs=CONFIG["stage2_max_epochs"],
                    patience=CONFIG["stage2_patience"],
                    device=device,
                    mean_weight=lam,
                    verbose=False,
                    window=seq_len
                )
                
                combo_df = pd.concat([train_full, test]).sort_values(by=['series_id', 'date']).reset_index(drop=True)
                q_preds, m_preds = predict_stage2(model, device, combo_df, window=seq_len)
                
                combo_df['_row_key'] = list(zip(combo_df['series_id'], combo_df['date']))
                test_key = set(zip(test['series_id'], test['date']))
                test_mask = combo_df['_row_key'].isin(test_key).values
                combo_df.drop(columns=['_row_key'], inplace=True)

                q_preds_test = q_preds[test_mask]
                m_preds_test = m_preds[test_mask]
                
                q10 = q_preds_test[:, 0]
                q50 = q_preds_test[:, 1]
                q90 = q_preds_test[:, 2]
                
                spl = scaled_pinball_loss(y_true, q10, q50, q90, y_train_full)
                mse = float(np.mean((y_true - m_preds_test)**2))
                
                all_rows.append({
                    "dataset": dataset,
                    "origin": origin_idx,
                    "seed": seed,
                    "lambda": lam,
                    "SPL": spl,
                    "MSE": mse
                })
        
    res_df = pd.DataFrame(all_rows)
    print("\n--- Summary by Lambda ---")
    summary = res_df.groupby("lambda")[["SPL", "MSE"]].agg(["mean", "std"])
    print(summary)
    
    out_csv = f"lambda_ablation_{dataset}_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    return res_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="carparts", choices=["carparts", "uci"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--n-origins", type=int, default=3)
    parser.add_argument("--csv-path", default=None)
    args = parser.parse_args()
    run_ablation(dataset=args.dataset, seeds=args.seeds, n_origins=args.n_origins, csv_path=args.csv_path)
