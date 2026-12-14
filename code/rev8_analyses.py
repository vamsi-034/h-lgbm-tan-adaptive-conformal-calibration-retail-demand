"""Second-round reviewer analyses for TCSST-26-779 (no model training).

Reads the stored per-row forecasts of one results folder and writes CSV tables
to <results>/analyses/. Every table reports mean ± population sd over the
15 runs (3 origins x 5 seeds) of each dataset.

  python code/rev8_analyses.py --rev rev8                # all analyses
  python code/rev8_analyses.py --rev rev8 --only c4 c6   # a subset

c4  : missed occurrences (gate = 0 on positive-demand days)          (comment 4)
c6  : Mixture coupling as an 80% bound [0, q0.80] vs the 90% bound   (comment 6)
c9  : per-series coverage; per-series ACI vs the shared (pooled) ACI (comment 9)
c13 : upper-bound coverage and shortfall by demand size              (comment 13)
c8  : calibration-sample size, sparsity and drift sensitivity of the
      additive score (needs <results>/calibration/ and series_stats/) (comment 8)
check: recomputes the stored calibration shifts from <results>/calibration/
      and compares them with run_meta (run this first)
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from H_LGBM_TAN_v4 import aci_calendar, mondrian_cqr, apply_mondrian  # noqa: E402

TAU = np.array([0.10, 0.50, 0.90])
ALPHA = 0.20
DATASETS = ("uci", "carparts", "m5")


# ----------------------------------------------------------------- helpers
def runs(res, ds):
    out = []
    for f in sorted(glob.glob(str(res / "predictions" / f"{ds}_o*_s*.csv.gz"))):
        stem = Path(f).name.replace(".csv.gz", "")
        meta = json.load(open(res / "run_meta" / f"{stem}.json"))
        p = pd.read_csv(f)
        p["date"] = pd.to_datetime(p["date"])
        out.append((stem, meta, p))
    if len(out) != 15:
        raise SystemExit(f"{ds}: expected 15 prediction files, found {len(out)}")
    return out


def cov(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else np.nan


def mis(y, lo, hi, a=ALPHA):
    return float(np.mean(hi - lo + (2 / a) * np.maximum(0, lo - y) + (2 / a) * np.maximum(0, y - hi)))


def spl(y, q10, q50, q90, S1):
    t = 0.0
    for q, x in zip(TAU, (q10, q50, q90)):
        e = y - x
        t += np.mean(np.maximum(q * e, (q - 1) * e))
    return float(t / 3 / S1)


def summarise(rows, keys):
    d = pd.DataFrame(rows)
    num = [c for c in d.columns if c not in keys and c != "run"]
    g = d.groupby(keys, sort=False)[num]
    m, s = g.mean(), g.std(ddof=0)
    out = m.copy()
    for c in num:
        out[c] = [f"{a:.3f} ± {b:.3f}" if np.isfinite(a) else "—" for a, b in zip(m[c], s[c])]
    return out.reset_index(), m.reset_index()


def write(res, name, rows, keys):
    od = res / "analyses"
    od.mkdir(exist_ok=True)
    fmt, raw = summarise(rows, keys)
    fmt.to_csv(od / f"{name}.csv", index=False)
    raw.to_csv(od / f"{name}_mean.csv", index=False)
    print(f"\n=== {name}\n" + fmt.to_string(index=False))


INTERVALS = {  # label: (q10 col, q90 col)
    "Soft": ("q10_soft", "q90_soft"),
    "Hybrid": ("q10_hybrid", "q90_hybrid"),
    "Mixture (90% bound)": ("q10_mixture", "q90_mixture"),
    "Soft + ACI": ("q10_soft_aci", "q90_soft_aci"),
    "Hybrid + Mondrian CQR": ("q10_hyb_mondrian", "q90_hyb_mondrian"),
    "Soft + Mondrian CQR": ("q10_soft_mondrian", "q90_soft_mondrian"),
    "Hybrid + additive ACI (pos.)": ("q10_hybrid_addaci_pos", "q90_hybrid_addaci_pos"),
    "Soft + additive ACI (pos.)": ("q10_soft_addaci_pos", "q90_soft_addaci_pos"),
}


# ----------------------------------------------------------------- comment 4
def c4(res):
    rows = []
    for ds in DATASETS:
        for stem, meta, p in runs(res, ds):
            y = p.y.values
            pos = y > 0
            for grp, m in (("caught (gate = 1)", pos & (p.gate_theta.values == 1)),
                           ("missed (gate = 0)", pos & (p.gate_theta.values == 0))):
                r = {"dataset": ds, "group": grp, "run": stem,
                     "share of positive days": m.sum() / pos.sum(),
                     "mean demand": float(y[m].mean()),
                     "mean p_hat": float(p.p_hat.values[m].mean()),
                     "scaled AE hybrid point": float(np.mean(np.abs(y[m] - p.point_hybrid.values[m])) / meta["S1"]),
                     "scaled AE hard point": float(np.mean(np.abs(y[m] - p.point_hard.values[m])) / meta["S1"])}
                for lab, (a, b) in INTERVALS.items():
                    r[f"Cov {lab}"] = cov(y[m], p[a].values[m], p[b].values[m])
                rows.append(r)
    write(res, "c4_missed_occurrences", rows, ["dataset", "group"])


# ----------------------------------------------------------------- comment 6
def mixture_quantile(p_hat, qraw, t):
    """Same rule as coupled_output_mixture: 0 if t <= 1 - p, else the
    conditional-on-positive quantile at (t - (1 - p)) / p, linearly
    interpolated between the stored 0.1/0.5/0.9 TAN quantiles (np.interp
    holds the end values outside [0.1, 0.9])."""
    p = np.maximum(p_hat, 1e-6)
    lev = np.clip((t - (1 - p)) / p, 0, 1)
    out = np.empty(len(p))
    for i in range(len(p)):
        out[i] = 0.0 if t <= 1 - p[i] else np.interp(lev[i], TAU, qraw[i])
    return out


def c6(res):
    rows, chk = [], []
    for ds in DATASETS:
        for stem, meta, p in runs(res, ds):
            y = p.y.values
            qraw = p[["q10_raw_tan", "q50_raw_tan", "q90_raw_tan"]].values
            q90r = mixture_quantile(p.p_hat.values, qraw, 0.90)
            chk.append(float(np.max(np.abs(q90r - p.q90_mixture.values))))
            u80 = mixture_quantile(p.p_hat.values, qraw, 0.80)
            # nominal-80% Mixture interval: [0, q0.80] where q0.10 = 0 (p_hat <= 0.90),
            # otherwise the equal-tailed [q0.10, q0.90]
            lo_mix = p.q10_mixture.values
            hi80 = np.where(lo_mix > 0, p.q90_mixture.values, u80)
            ytail = meta["y_tail"]
            for lab, lo, hi in (("Mixture, as in paper [q0.10, q0.90] (nominal 90% where p_hat <= 0.90)", lo_mix, p.q90_mixture.values),
                                ("Mixture, nominal 80% [0, q0.80] (equal-tailed where p_hat > 0.90)", lo_mix, hi80),
                                ("Soft + ACI (80% interval)", p.q10_soft_aci.values, p.q90_soft_aci.values),
                                ("Soft + additive ACI pos. (80% interval)", p.q10_soft_addaci_pos.values, p.q90_soft_addaci_pos.values),
                                ("Hybrid + additive ACI pos. (80% interval)", p.q10_hybrid_addaci_pos.values, p.q90_hybrid_addaci_pos.values)):
                pos, tl = y > 0, y > ytail
                rows.append({"dataset": ds, "interval": lab, "run": stem,
                             "Cov(all)": cov(y, lo, hi), "Cov(occ)": cov(y[pos], lo[pos], hi[pos]),
                             "Cov(tail)": cov(y[tl], lo[tl], hi[tl]),
                             "mean width / S1": float(np.mean(hi - lo)) / meta["S1"],
                             "MIS (a=0.20) / S1": mis(y, lo, hi) / meta["S1"],
                             "share of rows with zero upper bound": float(np.mean(hi <= 0))})
    print(f"[c6] max |recomputed q0.90 - stored q90_mixture| = {max(chk):.2e}")
    if max(chk) > 1e-4:
        raise SystemExit("c6: recomputed Mixture quantile does not match the stored one; stop and report")
    write(res, "c6_mixture_80", rows, ["dataset", "interval"])


# ----------------------------------------------------------------- comment 9
def per_series_aci(p, lo_col, hi_col, additive, positive_only):
    lo = np.empty(len(p)); hi = np.empty(len(p))
    for _, idx in p.groupby("series_id").indices.items():
        a, b, _ = aci_calendar(p[lo_col].values[idx], p[hi_col].values[idx], p.y.values[idx],
                               p.date.values[idx], alpha=ALPHA, gamma=0.02,
                               additive=additive, positive_only=positive_only)
        lo[idx], hi[idx] = a, b
    return lo, hi


def c9(res):
    rows, disp = [], []
    for ds in DATASETS:
        for stem, meta, p in runs(res, ds):
            y = p.y.values
            sets = {
                "Soft + ACI, shared state (paper)": (p.q10_soft_aci.values, p.q90_soft_aci.values),
                "Soft + ACI, per-series state": per_series_aci(p, "q10_soft_cqr", "q90_soft_cqr", False, False),
                "Soft + additive ACI pos., shared state (paper)": (p.q10_soft_addaci_pos.values, p.q90_soft_addaci_pos.values),
                "Soft + additive ACI pos., per-series state": per_series_aci(p, "q10_soft_pooladd_pos", "q90_soft_pooladd_pos", True, True),
            }
            for lab, (lo, hi) in sets.items():
                pos = y > 0
                d = pd.DataFrame({"s": p.series_id.values, "in": (y >= lo) & (y <= hi), "pos": pos})
                cs = d.groupby("s")["in"].mean()
                co = d[d.pos].groupby("s")["in"].mean()
                q50_col = "q50_soft"
                rows.append({"dataset": ds, "configuration": lab, "run": stem,
                             "SPL": spl(y, lo, p[q50_col].values, hi, meta["S1"]),
                             "Cov(all)": cov(y, lo, hi), "Cov(occ)": cov(y[pos], lo[pos], hi[pos]),
                             "series Cov(all): 10th pct": float(cs.quantile(0.10)),
                             "series Cov(all): median": float(cs.median()),
                             "series Cov(all): 90th pct": float(cs.quantile(0.90)),
                             "share of series with Cov(all) in [0.70, 0.90]": float(cs.between(0.70, 0.90).mean()),
                             "series Cov(occ): median": float(co.median()),
                             "share of series with Cov(occ) >= 0.80": float((co >= 0.80).mean())})
    write(res, "c9_per_series_aci", rows, ["dataset", "configuration"])


# ----------------------------------------------------------------- comment 13
def c13(res):
    rows = []
    bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf)]
    for ds in DATASETS:
        for stem, meta, p in runs(res, ds):
            y, yt = p.y.values, meta["y_tail"]
            for a, b in bins:
                m = (y > 0) & (y > a * yt) & (y <= b * yt)
                lab = f"({a:g}, {b:g}] x y_tail" if np.isfinite(b) else f"> {a:g} x y_tail"
                r = {"dataset": ds, "demand bin": lab, "run": stem,
                     "share of positive days": m.sum() / (y > 0).sum()}
                for il, (lo_c, hi_c) in INTERVALS.items():
                    hi = p[hi_c].values[m]
                    r[f"P(y <= upper) {il}"] = float(np.mean(y[m] <= hi)) if m.any() else np.nan
                    r[f"shortfall/y_tail {il}"] = float(np.mean(np.maximum(0, y[m] - hi)) / yt) if m.any() else np.nan
                rows.append(r)
    write(res, "c13_upper_bound_by_demand_size", rows, ["dataset", "demand bin"])


# ----------------------------------------------------------------- comment 8
def c8(res, n_rep=20, seed=0):
    cal_dir, st_dir = res / "calibration", res / "series_stats"
    if not cal_dir.exists():
        raise SystemExit("c8: results/<rev>/calibration/ is missing (needs the new pipeline run)")
    rng = np.random.default_rng(seed)
    rows, spars, drift = [], [], []
    for ds in DATASETS:
        for stem, meta, p in runs(res, ds):
            c = pd.read_csv(cal_dir / f"{stem}.csv.gz", parse_dates=["date"])
            y, yc = p.y.values, c.y.values
            pos_c = yc > 0
            cdates = np.sort(c.date.unique())
            for frac in (0.10, 0.25, 0.50, 1.00):
                for rep in range(n_rep if frac < 1 else 1):
                    k = max(1, int(round(frac * len(cdates))))
                    keep = np.isin(c.date.values, rng.choice(cdates, k, replace=False))
                    for bb in ("hybrid", "soft"):
                        m = keep & pos_c
                        if m.sum() == 0:
                            continue
                        Q = mondrian_cqr(c[f"q10_{bb}"].values[m], c[f"q90_{bb}"].values[m], yc[m],
                                         np.zeros(m.sum()), alpha=ALPHA)
                        lo, hi = apply_mondrian(p[f"q10_{bb}"].values, p[f"q90_{bb}"].values, np.zeros(len(y)), Q)
                        rows.append({"dataset": ds, "backbone": bb, "share of calibration dates": frac,
                                     "run": f"{stem}_r{rep}", "calibration positive days": int(m.sum()),
                                     "Qn": Q[0.0], "SPL": spl(y, lo, p[f"q50_{bb}"].values, hi, meta["S1"]),
                                     "Cov(all)": cov(y, lo, hi), "Cov(occ)": cov(y[y > 0], lo[y > 0], hi[y > 0])})
            # sparsity: coverage on positive days by Syntetos-Boylan class of the series
            st = pd.read_csv(st_dir / f"{ds}_o{meta['origin']}.csv")
            cls = p.series_id.map(st.set_index("series_id")["category"]).values
            for lab, (a, b) in (("Soft + additive ACI pos.", ("q10_soft_addaci_pos", "q90_soft_addaci_pos")),
                                ("Hybrid + additive ACI pos.", ("q10_hybrid_addaci_pos", "q90_hybrid_addaci_pos")),
                                ("Soft + pooled additive CQR pos.", ("q10_soft_pooladd_pos", "q90_soft_pooladd_pos"))):
                for k in ("smooth", "erratic", "intermittent", "lumpy"):
                    m = (cls == k) & (y > 0)
                    spars.append({"dataset": ds, "configuration": lab, "class": k, "run": stem,
                                  "share of positive days": m.sum() / (y > 0).sum(),
                                  "Cov(occ)": cov(y[m], p[a].values[m], p[b].values[m])})
                # drift: first vs second half of the test window
                d0 = np.sort(p.date.unique()); half = d0[len(d0) // 2]
                for part, m in (("first half of test window", p.date.values < half),
                                ("second half of test window", p.date.values >= half)):
                    mm = m & (y > 0)
                    drift.append({"dataset": ds, "configuration": lab, "part": part, "run": stem,
                                  "Cov(occ)": cov(y[mm], p[a].values[mm], p[b].values[mm])})
    write(res, "c8_calibration_size", rows, ["dataset", "backbone", "share of calibration dates"])
    write(res, "c8_sparsity_class", spars, ["dataset", "configuration", "class"])
    write(res, "c8_drift_halves", drift, ["dataset", "configuration", "part"])


def check(res):
    """The shifts recomputed from the stored calibration rows must equal the
    shifts the pipeline logged in run_meta."""
    worst = 0.0
    for ds in DATASETS:
        dates_ok = True
        for stem, meta, p in runs(res, ds):
            c = pd.read_csv(res / "calibration" / f"{stem}.csv.gz", parse_dates=["date"])
            assert c.date.max() < p.date.min(), f"{stem}: calibration dates overlap the test window"
            yc, pos = c.y.values, c.y.values > 0
            for bb in ("hybrid", "soft"):
                Q = mondrian_cqr(c[f"q10_{bb}"].values[pos], c[f"q90_{bb}"].values[pos], yc[pos],
                                 np.zeros(pos.sum()), alpha=ALPHA)[0.0]
                worst = max(worst, abs(Q - meta[f"Qn_{bb}_pooladd_pos"]))
                Qa = mondrian_cqr(c[f"q10_{bb}"].values, c[f"q90_{bb}"].values, yc,
                                  np.zeros(len(yc)), alpha=ALPHA)[0.0]
                worst = max(worst, abs(Qa - meta[f"Qn_{bb}_pooladd_all"]))
            Qm = mondrian_cqr(c.q10_hybrid.values, c.q90_hybrid.values, yc, c.gate_theta.values, alpha=ALPHA)
            for g in (0.0, 1.0):
                if g in Qm:
                    worst = max(worst, abs(Qm[g] - meta[f"Qn_mondrian_hyb_g{int(g)}"]))
            for k in ("n_tune_dates", "n_cal_dates", "tan_epochs_run"):
                if k not in meta:
                    raise SystemExit(f"check: run_meta {stem} lacks '{k}'")
        print(f"[check] {ds}: calibration files consistent so far (max |diff| {worst:.2e})")
    if worst > 1e-6:
        raise SystemExit(f"check FAILED: recomputed shift differs from run_meta by {worst:.2e}")
    print("[check] PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="rev8")
    ap.add_argument("--only", nargs="*", default=["check", "c4", "c6", "c9", "c13", "c8"])
    a = ap.parse_args()
    res = ROOT / "results" / a.rev
    for k in a.only:
        print(f"\n##### {k}", flush=True)
        globals()[k](res)
