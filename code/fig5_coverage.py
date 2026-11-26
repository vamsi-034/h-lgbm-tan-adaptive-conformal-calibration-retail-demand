#!/usr/bin/env python3
"""fig5_coverage.py -- Fig. 5 from results/rev2/uci_results.csv (UCI).
Usage: python fig5_coverage.py [../results/rev2/uci_results.csv]
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "results" / "rev2" / "uci_results.csv"
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV

r = pd.read_csv(csv_path).set_index("Model")
rows = [
    ("Hard", "H-LGBM-TAN (hard)"),
    ("Mixture", "H-LGBM-TAN (mixture)"),
    ("Hybrid + CQR", "H-LGBM-TAN Hybrid + CQR"),
    ("Soft +\nMondrian CQR", "H-LGBM-TAN Soft + Mondrian CQR"),
    ("Hybrid +\nMondrian CQR", "H-LGBM-TAN Hybrid + Mondrian CQR"),
    ("Soft + ACI\n(γ = 0.02)", "H-LGBM-TAN + ACI"),
    ("Soft + AgACI", "H-LGBM-TAN + AgACI"),
]

print(f"Plotted coverage values from {csv_path}:")
for label, model in rows:
    ca_m, ca_s = r.loc[model, "Cov(all) (mean)"], r.loc[model, "Cov(all) (std)"]
    co_m, co_s = r.loc[model, "Cov(occ) (mean)"], r.loc[model, "Cov(occ) (std)"]
    flat_label = label.replace("\n", " ")
    print(f"  {flat_label:24s} [{model:32s}] | Cov(all)={ca_m:.3f} ± {ca_s:.3f} ({ca_m:.6f} ± {ca_s:.6f}) | Cov(occ)={co_m:.3f} ± {co_s:.3f} ({co_m:.6f} ± {co_s:.6f})")

x = np.arange(len(rows))
w = 0.38
fig, ax = plt.subplots(figsize=(9.5, 4))
for k, (col, lab) in enumerate([("Cov(all)", "Cov(all)"), ("Cov(occ)", "Cov(occ)")]):
    m = [r.loc[k_[1], f"{col} (mean)"] for k_ in rows]
    s = [r.loc[k_[1], f"{col} (std)"] for k_ in rows]
    ax.bar(x + (k - 0.5) * w, m, w, yerr=s, capsize=3, label=lab)
ax.axhline(0.80, color="k", ls="--", lw=1, label="0.80 target")
ax.set_xticks(x)
ax.set_xticklabels([a for a, _ in rows])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Empirical coverage")
ax.legend(loc="upper left", ncol=3, fontsize=8)
plt.tight_layout()

out_dir = REPO_ROOT / "figures"
out_dir.mkdir(parents=True, exist_ok=True)
png_path = out_dir / "fig5_coverage_calibration.png"
pdf_path = out_dir / "fig5_coverage_calibration.pdf"
plt.savefig(png_path, dpi=300)
plt.savefig(pdf_path)
plt.close(fig)
print(f"saved {png_path} and {pdf_path}")