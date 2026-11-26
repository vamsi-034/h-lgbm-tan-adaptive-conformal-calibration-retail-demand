#!/usr/bin/env python3
"""DeepAR (Negative Binomial) baseline evaluation across synthetic, UCI, M5, and Car Parts."""
import argparse
from pathlib import Path
import torch

try:
    from gluonts.torch.distributions import NegativeBinomialOutput
    from gluonts.torch.model.deepar import DeepAREstimator
except ImportError:
    print("Error: gluonts not installed. Run 'pip install gluonts torch'")
    raise SystemExit(1)

from rev4_gluonts_utils import REV4_DIR, run_glounts_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "uci", "m5", "carparts"],
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-list", type=int, nargs="+", default=None)
    parser.add_argument("--origins", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--outdir", type=str, default=str(REV4_DIR))
    parser.add_argument("--out-csv", type=str, default=None)
    parser.add_argument("--accelerator", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--no-save-preds", action="store_true")
    args = parser.parse_args()

    accel = args.accelerator
    if accel == "gpu" and not torch.cuda.is_available():
        accel = "cpu"

    seeds = args.seed_list if args.seed_list is not None else [42 + i for i in range(args.seeds)]
    out_dir = Path(args.outdir).resolve()
    is_full = (args.origins == [0, 1, 2]) and (len(seeds) == 5)
    if args.out_csv:
        csv_path = Path(args.out_csv).resolve()
    elif is_full:
        csv_path = out_dir / f"deepar_{args.dataset}_results.csv"
    else:
        csv_path = out_dir / f"deepar_{args.dataset}_partial_results.csv"

    def build_estimator(*, spec, max_epochs, monitor, root_dir):
        tkw = {
            "max_epochs": max_epochs,
            "accelerator": accel,
            "gradient_clip_val": 1.0,
            "callbacks": [monitor],
            "default_root_dir": str(root_dir),
            "enable_progress_bar": False,
        }
        if accel == "gpu":
            tkw["devices"] = 1
        return DeepAREstimator(
            freq=spec["gluonts_freq"],
            prediction_length=spec["horizon"],
            context_length=spec["context_length"],
            distr_output=NegativeBinomialOutput(),
            num_layers=2,
            hidden_size=40,
            lr=3e-4,
            trainer_kwargs=tkw,
        )

    df_res = run_glounts_experiment(
        model_key="deepar",
        build_estimator_fn=build_estimator,
        dataset_name=args.dataset,
        seeds=seeds,
        origin_indices=args.origins,
        max_epochs=args.epochs,
        out_dir=out_dir,
        csv_path=csv_path,
        save_predictions=not args.no_save_preds,
        retry_diverged=is_full,
    )

    print("\n--- DeepAR Final Results (mean ± ddof=0 sd) ---")
    num_cols = [c for c in df_res.columns if c not in ("origin", "seed", "finite_ok", "retried_divergence")]
    for c in num_cols:
        print(f"  {c:16s}: {df_res[c].mean():.4f} ± {df_res[c].std(ddof=0):.4f}")


if __name__ == "__main__":
    main()
