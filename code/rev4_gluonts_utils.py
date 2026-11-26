#!/usr/bin/env python3
"""Shared data loading, GluonTS formatting, alignment, and metric helpers for rev4
DeepAR and TFT evaluations on synthetic, UCI, M5 (500 series), and Car Parts (Snyder 1,046).
"""
from pathlib import Path
import time

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from gluonts.dataset.pandas import PandasDataset
from gluonts.evaluation import make_evaluation_predictions

from H_LGBM_TAN_v4 import (
    CONFIG,
    build_features,
    compute_crps,
    compute_mase,
    compute_mis,
    compute_rmsse,
    compute_spec,
    load_data,
    rolling_origin_splits,
    scaled_pinball_loss,
    stratified_coverage,
    tail_metrics,
)
from m5_run_500 import load_m5_random_500


CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
REV4_DIR = REPO_ROOT / "results" / "rev4"

DAILY_REAL_COLS = [
    "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28",
    "day_of_week_sin", "day_of_week_cos",
]
MONTHLY_REAL_COLS = [
    "lag_1", "lag_3", "lag_6", "lag_12",
    "roll_mean_3", "roll_mean_6",
    "month_of_year_sin", "month_of_year_cos",
]


class FiniteLossMonitor(pl.Callback):
    """Lightning callback tracking whether any training epoch produced NaN/Inf train_loss."""

    def __init__(self):
        super().__init__()
        self.nonfinite_loss = False
        self.nonfinite_epochs = []

    def on_train_epoch_end(self, trainer, pl_module):
        loss = trainer.callback_metrics.get("train_loss")
        if loss is not None:
            val = float(loss.detach().cpu().item()) if torch.is_tensor(loss) else float(loss)
            if not np.isfinite(val):
                self.nonfinite_loss = True
                self.nonfinite_epochs.append(int(trainer.current_epoch))


def set_reproducible_seed(seed: int) -> None:
    """Seed NumPy and PyTorch CPU/CUDA RNGs without altering data-loader order."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dataset_spec(dataset_name: str) -> dict:
    """Return pipeline frequency, GluonTS period frequency, date_range freq, horizon, and features."""
    if dataset_name == "carparts":
        return {
            "pipeline_freq": "monthly",
            "gluonts_freq": "M",  # Pandas 2.x to_period rejects 'MS'; 'M' aligns to month starts via freq='MS'
            "date_range_freq": "MS",
            "horizon": 6,
            "context_length": 6,
            "real_cols": MONTHLY_REAL_COLS,
        }
    if dataset_name in ("synthetic", "uci", "m5"):
        return {
            "pipeline_freq": "daily",
            "gluonts_freq": "D",
            "date_range_freq": "D",
            "horizon": CONFIG["test_horizon_days"],
            "context_length": CONFIG["test_horizon_days"],
            "real_cols": DAILY_REAL_COLS,
        }
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def prepare_dataset_and_splits(dataset_name: str, seed: int = 42):
    """Load dataset identically to H_LGBM_TAN_v4.run_full_experiment and return (processed_df, splits, spec)."""
    spec = get_dataset_spec(dataset_name)
    if dataset_name == "synthetic":
        raw_df = load_data(dataset="synthetic", seed=seed)
    elif dataset_name == "uci":
        raw_df = load_data(dataset="uci", seed=seed, cache_dir=str(REPO_ROOT / "data"))
    elif dataset_name == "m5":
        raw_df = load_m5_random_500(str(CODE_DIR / "m5_data"))
    elif dataset_name == "carparts":
        raw_df = load_data(
            dataset="carparts",
            seed=seed,
            csv_path=str(REPO_ROOT / "data" / "carparts_snyder1046.csv"),
            min_zero_frac=None,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    processed_df = build_features(raw_df, frequency=spec["pipeline_freq"])
    processed_df.dropna(inplace=True)
    splits = rolling_origin_splits(
        processed_df,
        n_origins=CONFIG["n_origins"],
        test_horizon_days=spec["horizon"],
        min_train_frac=CONFIG["train_frac_initial"],
    )
    return processed_df, splits, spec


def format_gluonts_dataset(df: pd.DataFrame, freq: str, real_cols: list[str], target: str = "sales"):
    """Format a long DataFrame into a GluonTS PandasDataset."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["series_id", "date"])
    out[real_cols] = out.groupby("series_id")[real_cols].ffill().bfill().fillna(0)
    ds = PandasDataset.from_long_dataframe(
        out,
        target=target,
        item_id="series_id",
        timestamp="date",
        freq=freq,
        feat_dynamic_real=real_cols,
    )
    return ds, real_cols


def check_nan_in_dataset(ds, name: str) -> int:
    """Warn if any target or dynamic real feature entry contains NaN/Inf."""
    n_nan = 0
    for entry in ds:
        target = np.asarray(entry["target"])
        n_nan += int(np.sum(~np.isfinite(target)))
        if "feat_dynamic_real" in entry:
            for feat in entry["feat_dynamic_real"]:
                n_nan += int(np.sum(~np.isfinite(np.asarray(feat))))
    if n_nan > 0:
        print(f"  [WARN] {name}: {n_nan} NaN/Inf values found in dataset entries")
    else:
        print(f"  [INFO] {name}: no NaN/Inf in dataset entries")
    return n_nan


def evaluate_and_save_split(
    *,
    model_key: str,
    dataset_name: str,
    origin_idx: int,
    seed: int,
    spec: dict,
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    forecasts,
    train_time: float,
    infer_time: float,
    nonfinite_loss: bool,
    out_dir: Path,
    save_predictions: bool = True,
) -> dict:
    """Align GluonTS forecasts strictly by (series_id, date), compute rev2/rev4 metrics, and save .csv.gz."""
    horizon = spec["horizon"]
    date_range_freq = spec["date_range_freq"]

    q10_map, q50_map, q90_map = {}, {}, {}
    for forecast in forecasts:
        sid = forecast.item_id
        dates = pd.date_range(start=forecast.start_date.to_timestamp(), periods=horizon, freq=date_range_freq)
        q10 = forecast.quantile(0.1)
        q50 = forecast.quantile(0.5)
        q90 = forecast.quantile(0.9)
        for d, q_lo, q_mid, q_hi in zip(dates, q10, q50, q90):
            key = (sid, d.strftime("%Y-%m-%d"))
            q10_map[key] = float(q_lo)
            q50_map[key] = float(q_mid)
            q90_map[key] = float(q_hi)

    test_sorted = test_df.sort_values(["series_id", "date"]).reset_index(drop=True)
    test_dates = pd.to_datetime(test_sorted["date"]).dt.strftime("%Y-%m-%d")
    keys = list(zip(test_sorted["series_id"].tolist(), test_dates.tolist()))

    missing_keys = [k for k in keys if k not in q10_map]
    assert len(missing_keys) == 0, (
        f"Alignment failure on {dataset_name} o{origin_idx} s{seed}: "
        f"{len(missing_keys)} missing keys, e.g. {missing_keys[:5]}"
    )

    q10_pred = np.array([q10_map[k] for k in keys], dtype=float)
    q50_pred = np.array([q50_map[k] for k in keys], dtype=float)
    q90_pred = np.array([q90_map[k] for k in keys], dtype=float)
    assert len(q50_pred) == len(test_sorted), "Evaluated row count mismatch vs test_df!"

    train_sorted = train_val_df.sort_values(["series_id", "date"]).reset_index(drop=True)
    y_true = test_sorted["sales"].values.astype(float)
    y_train_full = train_sorted["sales"].values.astype(float)

    y_pos_train = y_train_full[y_train_full > 0]
    y_tail = float(np.quantile(y_pos_train, 0.90)) if len(y_pos_train) > 0 else 0.0

    cov = stratified_coverage(y_true, q10_pred, q90_pred)
    tm = tail_metrics(y_true, q10_pred, q90_pred, y_tail)

    if save_predictions:
        pred_dir = out_dir / f"predictions_{model_key}"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / f"{dataset_name}_o{origin_idx}_s{seed}.csv.gz"
        pd.DataFrame({
            "series_id": test_sorted["series_id"].values,
            "date": test_dates.values,
            "y": y_true,
            "q10": q10_pred,
            "q50": q50_pred,
            "q90": q90_pred,
        }).to_csv(pred_path, index=False, compression="gzip")

    preds_finite = bool(
        np.all(np.isfinite(q10_pred)) and np.all(np.isfinite(q50_pred)) and np.all(np.isfinite(q90_pred))
    )
    metrics = {
        "origin": origin_idx,
        "seed": seed,
        "n_test": int(len(test_sorted)),
        "MASE": compute_mase(y_true, q50_pred, y_train_full),
        "RMSSE": compute_rmsse(y_true, q50_pred, y_train_full),
        "SPL": scaled_pinball_loss(y_true, q10_pred, q50_pred, q90_pred, y_train_full),
        "CRPS": compute_crps(y_true, q10_pred, q50_pred, q90_pred),
        "MIS": compute_mis(y_true, q10_pred, q90_pred, alpha=0.20),
        "MIS_a010": compute_mis(y_true, q10_pred, q90_pred, alpha=0.10),
        "SPEC": compute_spec(y_true, q50_pred),
        "Cov(all)": cov["overall"],
        "Cov(occ)": cov["occurrence"],
        "Cov(tail)": tm["Cov(tail)"],
        "Shortfall(tail)": tm["Shortfall(tail)"],
        "n_tail": tm["n_tail"],
        "train_time": float(train_time),
        "infer_time": float(infer_time),
        "finite_ok": bool(preds_finite and (not nonfinite_loss)),
    }
    scalar_finite = all(
        np.isfinite(metrics[k])
        for k in ["MASE", "RMSSE", "SPL", "CRPS", "MIS", "MIS_a010", "SPEC", "Cov(all)", "Cov(occ)"]
    )
    metrics["finite_ok"] = bool(metrics["finite_ok"] and scalar_finite)
    return metrics


def run_glounts_experiment(
    *,
    model_key: str,
    build_estimator_fn,
    dataset_name: str,
    seeds: list[int],
    origin_indices: list[int],
    max_epochs: int,
    out_dir: Path,
    csv_path: Path,
    save_predictions: bool = True,
    retry_diverged: bool = True,
) -> pd.DataFrame:
    """Run rolling-origin evaluation with caching, incremental CSV saving, and Step-3 divergence retry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_data = None
    if dataset_name != "synthetic":
        cached_data = prepare_dataset_and_splits(dataset_name, seed=seeds[0])

    def _run_one(seed: int, origin_idx: int) -> dict:
        set_reproducible_seed(seed)
        if cached_data is not None:
            _, splits, spec = cached_data
        else:
            _, splits, spec = prepare_dataset_and_splits(dataset_name, seed=seed)

        split = splits[origin_idx]
        train_val_df = split["train_full"].sort_values(["series_id", "date"]).reset_index(drop=True)
        test_df = split["test"].sort_values(["series_id", "date"]).reset_index(drop=True)
        full_df = pd.concat([train_val_df, test_df]).sort_values(["series_id", "date"]).reset_index(drop=True)

        train_ds, _ = format_gluonts_dataset(train_val_df, freq=spec["gluonts_freq"], real_cols=spec["real_cols"])
        test_ds, _ = format_gluonts_dataset(full_df, freq=spec["gluonts_freq"], real_cols=spec["real_cols"])

        check_nan_in_dataset(train_ds, f"train_ds origin={origin_idx}")
        check_nan_in_dataset(test_ds, f"test_ds origin={origin_idx}")

        monitor = FiniteLossMonitor()
        root_dir = CODE_DIR / "lightning_logs" / f"rev4_{model_key}_{dataset_name}_o{origin_idx}_s{seed}"
        root_dir.mkdir(parents=True, exist_ok=True)
        estimator = build_estimator_fn(spec=spec, max_epochs=max_epochs, monitor=monitor, root_dir=root_dir)

        t0 = time.time()
        predictor = estimator.train(train_ds, cache_data=True)
        train_time = time.time() - t0

        t0 = time.time()
        forecast_it, _ = make_evaluation_predictions(dataset=test_ds, predictor=predictor, num_samples=100)
        forecasts = list(forecast_it)
        infer_time = time.time() - t0

        row = evaluate_and_save_split(
            model_key=model_key,
            dataset_name=dataset_name,
            origin_idx=origin_idx,
            seed=seed,
            spec=spec,
            train_val_df=train_val_df,
            test_df=test_df,
            forecasts=forecasts,
            train_time=train_time,
            infer_time=infer_time,
            nonfinite_loss=monitor.nonfinite_loss,
            out_dir=out_dir,
            save_predictions=save_predictions,
        )
        print(
            f"[{model_key}:{dataset_name}] o{origin_idx} s{seed} (n_test={row['n_test']}): "
            f"MASE={row['MASE']:.4f} SPL={row['SPL']:.4f} CRPS={row['CRPS']:.3f} MIS={row['MIS']:.2f} "
            f"Cov(all)={row['Cov(all)']:.4f} Cov(occ)={row['Cov(occ)']:.4f} "
            f"Cov(tail)={row['Cov(tail)']:.4f} finite={row['finite_ok']} "
            f"train={train_time:.1f}s infer={infer_time:.1f}s"
        )
        return row

    all_rows = []
    for seed in seeds:
        for origin_idx in origin_indices:
            print(f"\n--- {model_key.upper()} | {dataset_name} | Origin {origin_idx + 1}/3 | Seed {seed} ---")
            all_rows.append(_run_one(seed, origin_idx))
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    # Step 3 Divergence rule: if any run is non-finite or SPL > 10 * median(SPL), re-run once with same seed
    if retry_diverged and len(all_rows) >= 3:
        df_tmp = pd.DataFrame(all_rows)
        finite_spl = df_tmp.loc[df_tmp["SPL"].apply(np.isfinite), "SPL"]
        med_spl = float(finite_spl.median()) if len(finite_spl) > 0 else np.inf
        flagged_indices = [
            i for i, r in enumerate(all_rows)
            if (not r["finite_ok"]) or (not np.isfinite(r["SPL"])) or (r["SPL"] > 10.0 * med_spl)
        ]
        for idx in flagged_indices:
            old_r = all_rows[idx]
            print(
                f"\n[DIVERGENCE RETRY] {model_key}:{dataset_name} o{old_r['origin']} s{old_r['seed']} "
                f"(SPL={old_r['SPL']}, median={med_spl:.4f}, finite={old_r['finite_ok']}) -> re-running once..."
            )
            new_r = _run_one(int(old_r["seed"]), int(old_r["origin"]))
            new_r["retried_divergence"] = True
            all_rows[idx] = new_r
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    df_res = pd.DataFrame(all_rows)
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path} ({len(df_res)} rows)")
    return df_res
