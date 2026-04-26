"""
Phase 2: Compute summary statistics and correlation for all assets.
Outputs: stats_summary.csv, correlation_matrix.csv, and PNG charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "data"

# BTC trades 365 days; equities trade ~252 days
ANNUAL_DAYS = {"BTC-USD": 365, "default": 252}
RISK_FREE_RATE = 0.05  # annualised, approx US 3M T-bill

ASSET_LABELS = {
    "SPY": "US Equity (SPY)",
    "GLD": "Gold (GLD)",
    "TLT": "LT Treasury (TLT)",
    "VEU": "Intl Equity (VEU)",
    "BTC-USD": "Bitcoin (BTC)",
    "QAI": "Hedge Fund ETF (QAI)",
}


def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)


def annualisation_factor(ticker: str) -> int:
    return ANNUAL_DAYS.get(ticker, ANNUAL_DAYS["default"])


def compute_stats(returns: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in returns.columns:
        s = returns[col].dropna()
        n = annualisation_factor(col)
        ann_ret = s.mean() * n
        ann_vol = s.std() * np.sqrt(n)
        sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else np.nan

        # Max drawdown
        cum = (1 + s).cumprod()
        roll_max = cum.cummax()
        dd = (cum - roll_max) / roll_max
        max_dd = dd.min()

        records.append({
            "Asset": ASSET_LABELS.get(col, col),
            "Ann. Return": ann_ret,
            "Ann. Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_dd,
            "Start Date": s.index[0].date(),
            "# Days": len(s),
        })
    df = pd.DataFrame(records).set_index("Asset")
    return df


def plot_stats_table(stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.axis("off")
    display = stats[["Ann. Return", "Ann. Volatility", "Sharpe Ratio", "Max Drawdown"]].copy()
    display["Ann. Return"] = display["Ann. Return"].map("{:.1%}".format)
    display["Ann. Volatility"] = display["Ann. Volatility"].map("{:.1%}".format)
    display["Sharpe Ratio"] = display["Sharpe Ratio"].map("{:.2f}".format)
    display["Max Drawdown"] = display["Max Drawdown"].map("{:.1%}".format)
    tbl = ax.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    ax.set_title("Asset Summary Statistics (2010 – 2026, annualised, RF=5%)", fontsize=12, pad=12)
    plt.tight_layout()
    path = OUT_DIR / "stats_table.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def plot_correlation(returns: pd.DataFrame):
    # Use common date range (drop BTC NaN rows for correlation calc)
    corr = returns.dropna().rename(columns=ASSET_LABELS).corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_title("Pairwise Correlation Matrix (common date range)", fontsize=11)
    plt.tight_layout()
    path = OUT_DIR / "correlation_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def plot_cumulative_returns(returns: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in returns.columns:
        s = returns[col].dropna()
        cum = (1 + s).cumprod()
        ax.plot(cum.index, cum.values, label=ASSET_LABELS.get(col, col), linewidth=1.4)
    ax.set_title("Cumulative Returns (indexed to 1 at each asset's start date)", fontsize=11)
    ax.set_ylabel("Growth of $1")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / "cumulative_returns.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def main():
    returns = load_returns()

    stats = compute_stats(returns)
    stats.to_csv(OUT_DIR / "stats_summary.csv")
    print("\n=== Summary Statistics ===")
    print(stats[["Ann. Return", "Ann. Volatility", "Sharpe Ratio", "Max Drawdown"]].to_string())

    corr = returns.dropna().corr()
    corr.to_csv(OUT_DIR / "correlation_matrix.csv")
    print("\n=== Correlation Matrix (common date range) ===")
    print(corr.round(3).to_string())

    plot_stats_table(stats)
    plot_correlation(returns)
    plot_cumulative_returns(returns)
    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
