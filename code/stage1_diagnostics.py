#!/usr/bin/env python3
"""
stage1_diagnostics.py  -- Stage 1 (occurrence classifier) diagnostics on UCI, 3 origins x 5 seeds.
Run from the folder that contains H_LGBM_TAN_v4.py and data/uci_online_retail_processed.csv:
    python stage1_diagnostics.py
Writes: stage1_diagnostics_metrics.csv, fig3_stage1_roc_pr.png, fig4_occurrence_confusion_matrix.png
and prints the pooled numbers quoted in Section 5.2. Uses exactly the Stage 1 steps of run_single_split
(same splits, same inner/validation split, same seeds, Youden threshold chosen on the validation set).
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
sys.path.insert(0, ".")
import H_LGBM_TAN_v4 as P

raw = P.load_data(dataset="uci", seed=42)
df = P.build_features(raw, frequency="daily"); df.dropna(inplace=True)
splits = P.rolling_origin_splits(df, n_origins=P.CONFIG["n_origins"],
                                 test_horizon_days=P.CONFIG["test_horizon_days"],
                                 min_train_frac=P.CONFIG["train_frac_initial"])
fc = P.get_feature_cols(df)
rows, curves = [], []
for oi, s in enumerate(splits):
    ti = s["train_inner"]
    val = s["val"].sort_values(["series_id", "date"]).reset_index(drop=True)
    te = s["test"].sort_values(["series_id", "date"]).reset_index(drop=True)
    for seed in P.CONFIG["seeds"]:
        m = P.train_occurrence_classifier(ti[fc], (ti["sales"] > 0).astype(int), seed=seed)
        pv = P.predict_occurrence_prob(m, val[fc])
        th = P.optimize_threshold((val["sales"].values > 0).astype(int), pv, method="youden")
        pt = P.predict_occurrence_prob(m, te[fc])
        y = (te["sales"].values > 0).astype(int); g = (pt >= th).astype(int)
        tp = int(((g == 1) & (y == 1)).sum()); fp = int(((g == 1) & (y == 0)).sum())
        fn = int(((g == 0) & (y == 1)).sum()); tn = int(((g == 0) & (y == 0)).sum())
        rec = tp / (tp + fn); prec = tp / max(tp + fp, 1); spec = tn / (tn + fp)
        rows.append(dict(origin=oi + 1, origin_date=str(te["date"].min().date()) if hasattr(te["date"].min(), "date") else str(te["date"].min()),
                         seed=seed, n_test=len(y), pos_rate=y.mean(), theta_youden=th,
                         roc_auc=roc_auc_score(y, pt), pr_auc=average_precision_score(y, pt),
                         specificity=spec, recall=rec, precision=prec, f1=2 * prec * rec / (prec + rec),
                         tn=tn, fp=fp, fn=fn, tp=tp))
        curves.append((y, pt, th))
        print(oi + 1, seed, round(th, 3), round(rows[-1]["roc_auc"], 3), flush=True)
o = pd.DataFrame(rows); o.to_csv("stage1_diagnostics_metrics.csv", index=False)

tp, fp, fn, tn = (o[c].sum() for c in ["tp", "fp", "fn", "tn"])
print("\n=== Section 5.2 numbers (15 runs) ===")
print(f"ROC AUC  mean {o.roc_auc.mean():.3f}  std(ddof=0) {o.roc_auc.std(ddof=0):.3f}")
print(f"AP       mean {o.pr_auc.mean():.3f}  std(ddof=0) {o.pr_auc.std(ddof=0):.3f}   prevalence {o.pos_rate.mean():.3f}")
print(f"theta*   mean {o.theta_youden.mean():.3f}  std(ddof=0) {o.theta_youden.std(ddof=0):.3f}")
print(f"pooled recall {tp/(tp+fn):.3f}  precision {tp/(tp+fp):.3f}  specificity {tn/(tn+fp):.3f}  "
      f"F1 {2*tp/(2*tp+fp+fn):.3f}  missed positives {fn/(tp+fn):.1%}  n_test_total {int(o.n_test.sum())}")
print(f"mean of per-run recall {o.recall.mean():.3f}  precision {o.precision.mean():.3f}  "
      f"specificity {o.specificity.mean():.3f}  F1 {o.f1.mean():.3f}")

# Fig. 3: ROC and PR curves (mean curve over the 15 runs, Youden operating points)
grid = np.linspace(0, 1, 201)
tprs, precs = [], []
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for y, pt, th in curves:
    f, t, _ = roc_curve(y, pt); tprs.append(np.interp(grid, f, t)); ax[0].plot(f, t, color="0.8", lw=0.6)
    pr, rc, _ = precision_recall_curve(y, pt); ordr = np.argsort(rc)
    precs.append(np.interp(grid, rc[ordr], pr[ordr])); ax[1].plot(rc, pr, color="0.8", lw=0.6)
ax[0].plot(grid, np.mean(tprs, 0), color="C0", lw=2, label=f"mean ROC, AUC = {o.roc_auc.mean():.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[0].scatter(1 - o.specificity.mean(), o.recall.mean(), color="C3", zorder=5, label="mean Youden operating point")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC"); ax[0].legend(loc="lower right")
ax[1].plot(grid, np.mean(precs, 0), color="C0", lw=2, label=f"mean PR, AP = {o.pr_auc.mean():.3f}")
ax[1].axhline(o.pos_rate.mean(), color="k", ls="--", lw=0.8, label=f"no-skill = {o.pos_rate.mean():.3f}")
ax[1].scatter(o.recall.mean(), o.precision.mean(), color="C3", zorder=5, label="mean Youden operating point")
ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall"); ax[1].legend(loc="upper right")
plt.tight_layout(); plt.savefig("fig3_stage1_roc_pr.png", dpi=300); plt.close()

# Fig. 4: pooled confusion matrix (counts and row-normalised)
cm = np.array([[tn, fp], [fn, tp]]); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, mat, fmt, ttl in [(ax[0], cm, "{:,.0f}", "(a) Counts"), (ax[1], cmn, "{:.3f}", "(b) Row-normalised")]:
    a.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black")
    a.set_xticks([0, 1]); a.set_xticklabels(["Pred. zero", "Pred. positive"]); a.set_yticks([0, 1]); a.set_yticklabels(["Actual zero", "Actual positive"]); a.set_title(ttl)
plt.tight_layout(); plt.savefig("fig4_occurrence_confusion_matrix.png", dpi=300); plt.close()
print("saved stage1_diagnostics_metrics.csv, fig3_stage1_roc_pr.png, fig4_occurrence_confusion_matrix.png")
