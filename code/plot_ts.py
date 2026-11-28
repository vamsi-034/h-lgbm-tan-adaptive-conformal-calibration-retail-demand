#!/usr/bin/env python3
"""F4: Generate revised two-panel Fig. 6 from rev2 sample_forecast_16014.csv
with calendar dates, Mixture one-sided [0, Q_0.90] label, fill_between step='mid',
full-scale panel (a) and 0-200 zoomed panel (b). Keeps rev2 figures intact.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    csv_file = REPO_ROOT / "results" / "rev7" / "sample_forecast_16014.csv"
    if not csv_file.exists():
        raise FileNotFoundError(f"Expected rev2 sample forecast CSV at {csv_file}")

    df = pd.read_csv(csv_file)
    s = df.head(60).copy().reset_index(drop=True)
    s["date_dt"] = pd.to_datetime(s["date"])
    dates = s["date_dt"]

    top3 = s.nlargest(3, "sales")
    print("Top 3 largest-demand dates in plotted 60-day window (UCI item 16014):")
    for idx, row in top3.iterrows():
        print(
            f"  Day {idx} ({row['date']}): actual={row['sales']:.0f}, "
            f"point={row['point_hybrid']:.2f}, "
            f"Mixture=[{row['q10_mixture']:.2f}, {row['q90_mixture']:.2f}], "
            f"Soft+ACI=[{row['q10_soft_aci']:.2f}, {row['q90_soft_aci']:.2f}]"
        )

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(13.5, 7.6), dpi=300,
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    for ax in (ax_top, ax_bot):
        ax.set_facecolor("white")
        ax.grid(True, linestyle="-", alpha=0.35, color="#d0d0d0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#222222")
        ax.spines["bottom"].set_color("#222222")
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)

        # Bands drawn with fill_between(..., step="mid")
        ax.fill_between(
            dates, s["q10_soft_aci"], s["q90_soft_aci"],
            step="mid", color="#72B4DB", alpha=0.45, zorder=1,
            label="Soft + ACI: 80% interval",
        )
        ax.fill_between(
            dates, 0.0, s["q90_mixture"],
            step="mid", color="#F3B864", alpha=0.55, zorder=2,
            label=r"Mixture coupling: $[0, Q_{0.90}]$ (one-sided 90% upper bound)",
        )
        ax.bar(
            dates, s["sales"],
            width=0.55, color="#5B6575", alpha=0.88, zorder=3,
            label="Actual demand",
        )
        ax.plot(
            dates, s["point_hybrid"],
            color="#D1451B", linestyle="--", linewidth=1.7,
            marker="o", markersize=3.2, zorder=4,
            label=r"Point forecast ($\hat{p}$-weighted ensemble)",
        )

    # Panel (a): full scale linear y-axis with existing 500 & 4,000 annotations
    y_top = max(4250.0, float(s[["sales", "q90_mixture", "q90_soft_aci"]].max().max()) * 1.08)
    ax_top.set_ylim(0, y_top)
    ax_top.set_ylabel("Sales volume", fontsize=11.5)
    ax_top.set_title("(a) Full scale", loc="left", fontsize=11, fontweight="bold", pad=4)

    handles, labels = ax_top.get_legend_handles_labels()
    # Order legend cleanly: Mixture, Soft + ACI, Point forecast, Actual demand
    order = [1, 0, 3, 2]
    ax_top.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left", frameon=True, framealpha=0.95, edgecolor="#D6D6D6", fontsize=9.8,
    )

    row_500 = s[s["sales"] == 500].iloc[0]
    row_4k = s[s["sales"] == 4000].iloc[0]
    ax_top.annotate(
        f"Actual 500; point {row_500['point_hybrid']:.1f}\n"
        f"Mixture [0.0, {row_500['q90_mixture']:.1f}]\n"
        f"Soft+ACI [0.0, {row_500['q90_soft_aci']:.1f}]",
        xy=(row_500["date_dt"], 500),
        xytext=(row_500["date_dt"] + pd.Timedelta(days=4), 1450),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        fontsize=9.2, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax_top.annotate(
        f"Actual 4,000; point {row_4k['point_hybrid']:.1f}\n"
        f"Mixture [0.0, {row_4k['q90_mixture']:.1f}]\n"
        f"Soft+ACI [0.0, {row_4k['q90_soft_aci']:.1f}]",
        xy=(row_4k["date_dt"], 4000),
        xytext=(row_4k["date_dt"] - pd.Timedelta(days=17), 2750),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        fontsize=9.2, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # Panel (b): zoomed 0-200 so bands are clearly visible
    ax_bot.set_ylim(0, 200)
    ax_bot.set_ylabel("Sales volume", fontsize=11.5)
    ax_bot.set_title("(b) Zoomed scale (0–200 units; spikes on 17 Sep and 29 Oct truncated)", loc="left", fontsize=11, fontweight="bold", pad=4)

    ax_bot.set_xlim(dates.min() - pd.Timedelta(days=1), dates.max() + pd.Timedelta(days=1))
    ax_bot.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_bot.set_xlabel("Date (2010)", fontsize=11.5, labelpad=8)

    fig.suptitle(
        "UCI item 16014, final rolling origin (seed 42)",
        fontsize=13, fontweight="bold", y=0.975,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])

    fig_dir = REPO_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for out in [
        fig_dir / "fig6_timeseries_forecast_rev3.png",
        fig_dir / "fig6_timeseries_forecast_rev3.pdf",
    ]:
        if out.suffix == ".png":
            plt.savefig(out, dpi=300)
        else:
            plt.savefig(out)
        print(f"Saved: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
