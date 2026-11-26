#!/usr/bin/env python3
"""fig5_coverage.py  -- Fig. 5 from results_summary.csv (UCI). Usage: python fig5_coverage.py [results_summary.csv]"""
import sys
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results_summary.csv").set_index("Model")
rows = [("Hard", "H-LGBM-TAN (hard)"), ("Mixture", "H-LGBM-TAN (mixture)"),
        ("Hybrid + CQR", "H-LGBM-TAN Hybrid + CQR"), ("Soft + ACI\n(γ = 0.02)", "H-LGBM-TAN + ACI"),
        ("Soft + AgACI", "H-LGBM-TAN + AgACI")]
x = np.arange(len(rows)); w = 0.38
fig, ax = plt.subplots(figsize=(7.5, 4))
for k, (col, lab) in enumerate([("Cov(all)", "Cov(all)"), ("Cov(occ)", "Cov(occ)")]):
    m = [r.loc[k_[1], f"{col} (mean)"] for k_ in rows]; s = [r.loc[k_[1], f"{col} (std)"] for k_ in rows]
    ax.bar(x + (k - 0.5) * w, m, w, yerr=s, capsize=3, label=lab)
ax.axhline(0.80, color="k", ls="--", lw=1, label="0.80 target")
ax.set_xticks(x); ax.set_xticklabels([a for a, _ in rows]); ax.set_ylim(0, 1.05); ax.set_ylabel("Empirical coverage")
ax.legend(loc="upper left", ncol=3, fontsize=8); plt.tight_layout(); plt.savefig("fig5_coverage_calibration.png", dpi=300)
print("saved fig5_coverage_calibration.png")