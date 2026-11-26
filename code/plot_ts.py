from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    csv_file = REPO_ROOT / "results" / "rev2" / "sample_forecast_16014.csv"
    if not csv_file.exists():
        raise FileNotFoundError(f"Expected rev2 sample forecast CSV at {csv_file}")

    df = pd.read_csv(csv_file)
    s = df.head(60).reset_index(drop=True)

    # Print top 3 largest-demand dates in plotted window (C7)
    top3 = s.nlargest(3, "sales")
    print("Top 3 largest-demand dates in plotted 60-day window (UCI item 16014):")
    for idx, row in top3.iterrows():
        print(
            f"  Day {idx} ({row['date']}): actual={row['sales']:.0f}, "
            f"point_hybrid={row['point_hybrid']:.2f}, "
            f"Mixture=[{row['q10_mixture']:.2f}, {row['q90_mixture']:.2f}], "
            f"Soft+ACI=[{row['q10_soft_aci']:.2f}, {row['q90_soft_aci']:.2f}]"
        )

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, linestyle="-", alpha=0.35, color="#d0d0d0", zorder=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # 1. Second band (lighter): Soft + ACI interval
    soft_aci_band = ax.bar(
        s.index,
        s["q90_soft_aci"] - s["q10_soft_aci"],
        bottom=s["q10_soft_aci"],
        width=0.72,
        color="#A6CEE3",
        alpha=0.50,
        zorder=1,
    )

    # 2. Main band: Mixture interval [Q0.10, Q0.90]
    mixture_band = ax.bar(
        s.index,
        s["q90_mixture"] - s["q10_mixture"],
        bottom=s["q10_mixture"],
        width=0.52,
        color="#F3B864",
        alpha=0.88,
        zorder=2,
    )

    # 3. Actual demand bars
    actual_bars = ax.bar(
        s.index,
        s["sales"],
        width=0.34,
        color="#5B6575",
        alpha=0.92,
        zorder=3,
    )

    # 4. Point forecast line with markers
    point_line = ax.plot(
        s.index,
        s["point_hybrid"],
        color="#D1451B",
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markersize=3.6,
        zorder=4,
    )

    y_top = max(4200.0, float(s[["sales", "q90_mixture", "q90_soft_aci"]].max().max()) * 1.08)
    ax.set_xlim(-1, len(s))
    ax.set_ylim(0, y_top)
    ax.set_xticks(range(0, len(s) + 1, 10))
    ax.set_xlabel("Time (days)", fontsize=12, labelpad=8)
    ax.set_ylabel("Sales volume", fontsize=12, labelpad=8)
    ax.set_title(
        "H-LGBM-TAN forecast on lumpy demand (UCI item 16014, final rolling origin): "
        "Mixture vs. H-LGBM-TAN + ACI",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    handles = [mixture_band, soft_aci_band, point_line[0], actual_bars]
    labels = [
        r"H-LGBM-TAN (mixture) 80% PI $[Q_{0.10}, Q_{0.90}]$",
        r"H-LGBM-TAN + ACI (soft) 80% PI $[Q_{0.10}, Q_{0.90}]$",
        "H-LGBM-TAN point forecast (hybrid)",
        "Actual demand",
    ]
    ax.legend(
        handles,
        labels,
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        edgecolor="#D6D6D6",
        fontsize=10.0,
    )

    # Callout annotations on top-2 spikes using plotted numbers
    top2 = top3.head(2)
    offsets = [(9.0, 1400.0), (31.0, 2900.0)]
    for (idx, row), (tx, ty) in zip(top2.sort_index().iterrows(), offsets):
        txt = (
            f"Actual {row['sales']:,.0f}; point {row['point_hybrid']:.1f}\n"
            f"Mixture [{row['q10_mixture']:.1f}, {row['q90_mixture']:.1f}]\n"
            f"Soft+ACI [{row['q10_soft_aci']:.1f}, {row['q90_soft_aci']:.1f}]"
        )
        ax.annotate(
            txt,
            xy=(idx, min(row["sales"], y_top * 0.96)),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
            fontsize=9.5,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    plt.tight_layout()

    fig_dir = REPO_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for out in [
        fig_dir / "fig6_timeseries_forecast_rev2.png",
        fig_dir / "fig6_timeseries_forecast_rev2.pdf",
    ]:
        if out.suffix == ".png":
            plt.savefig(out, dpi=300)
        else:
            plt.savefig(out)
        print(f"Saved: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
