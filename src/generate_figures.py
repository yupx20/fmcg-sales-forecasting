from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["figure.dpi"] = 300

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = DATA_DIR / "forecast_results"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_historical_trends():
    """Figure 1: Monthly revenue trends across all 7 unified product families by branch."""
    monthly = pd.read_csv(DATA_DIR / "monthly_sales.csv")
    monthly["month"] = pd.to_datetime(monthly["month"])

    items = sorted(monthly["item_id"].unique())
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes_flat = axes.flatten()
    fig.suptitle("Historical Monthly Revenue Trends by Branch & Product Family (Feb 2022 – Dec 2024)", fontsize=14, fontweight="bold", color="#0E3A5D")

    colors = {"PL-Central": "#0E3A5D", "PL-North": "#E65100", "PL-South": "#2E7D32"}

    for idx, item in enumerate(items):
        ax = axes_flat[idx]
        item_df = monthly[monthly["item_id"] == item]
        for branch, grp in item_df.groupby("branch"):
            ax.plot(grp["month"], grp["revenue"], label=branch, color=colors.get(branch, "#333333"), marker="o", markersize=2.5, linewidth=1.4)
        ax.set_title(f"Item: {item}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Revenue (USD)", fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.6)

    axes_flat[-1].axis("off")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "historical_monthly_trends.png", bbox_inches="tight")
    plt.close()
    print("Saved: historical_monthly_trends.png")


def plot_model_comparison():
    """Figure 2: Multi-model WAPE comparison across Naive, SES, Holt, Prophet."""
    comp = pd.read_csv(RESULTS_DIR / "forecast_model_comparison.csv")
    summary = comp.groupby("model")[["wape", "mae", "rmse"]].mean().reset_index().sort_values("wape")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    models = summary["model"].tolist()
    wape_vals = summary["wape"].tolist()
    best_model = models[0]
    palette = ["#2E7D32" if m == best_model else "#546E7A" for m in models]

    bars = ax.bar(models, wape_vals, color=palette, width=0.55, edgecolor="none")
    ax.set_title(f"Average Validation WAPE Across {comp.groupby(['branch', 'item_id', 'metric']).ngroups} Time Series (Lower is Better)", fontsize=12, fontweight="bold", color="#0E3A5D")
    ax.set_ylabel("WAPE (%)", fontsize=10)
    ax.set_ylim(0, max(wape_vals) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison_wape.png", bbox_inches="tight")
    plt.close()
    print("Saved: model_comparison_wape.png")


def plot_forecast_sample(metric: str, filename: str):
    """Plot 10-month forecast for PL-Central ITEM-MI-006."""
    monthly = pd.read_csv(DATA_DIR / "monthly_sales.csv")
    monthly["month"] = pd.to_datetime(monthly["month"])
    act = monthly[(monthly["branch"] == "PL-Central") & (monthly["item_id"] == "ITEM-MI-006")].sort_values("month")

    fcst = pd.read_csv(RESULTS_DIR / "forecast_10_months.csv")
    f_sub = fcst[(fcst["branch"] == "PL-Central") & (fcst["item_id"] == "ITEM-MI-006") & (fcst["metric"] == metric)].sort_values("period")
    f_dates = pd.to_datetime(f_sub["period"] + "-01")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(act["month"], act[metric], color="#0E3A5D", marker="o", markersize=4, linewidth=2, label="Historical Actuals (Feb 2022 – Dec 2024)")

    s_dates = [act["month"].iloc[-1]] + list(f_dates)
    s_vals = [act[metric].iloc[-1]] + list(f_sub["value"])
    s_lo = [act[metric].iloc[-1]] + list(f_sub["lower"])
    s_hi = [act[metric].iloc[-1]] + list(f_sub["upper"])

    ax.fill_between(s_dates, s_lo, s_hi, color="#FF9800", alpha=0.25, label="80% Prediction Interval")
    ax.plot(s_dates, s_vals, color="#E65100", marker="D", markersize=5, linestyle="--", linewidth=2.2, label=f"10-Month Forecast ({f_sub['model'].iloc[0]})")

    unit_lbl = "Units" if metric == "quantity" else "Revenue (USD)"
    if metric == "quantity":
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
    ax.set_title(f"Demand Forecast: PL-Central — ITEM-MI-006 ({unit_lbl})", fontsize=12, fontweight="bold", color="#0E3A5D")
    ax.set_ylabel(unit_lbl, fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


if __name__ == "__main__":
    plot_historical_trends()
    plot_model_comparison()
    plot_forecast_sample("revenue", "forecast_revenue_central_mi006.png")
    plot_forecast_sample("quantity", "forecast_quantity_central_mi006.png")
    print("All presentation figures successfully updated!")
