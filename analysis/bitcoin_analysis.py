"""
Phase 2 (BTC-specific): Beta analysis pre/post 2017, rolling statistics.
Outputs: btc_beta.csv and PNG charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats as scipy_stats
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "data"

RISK_FREE_RATE = 0.05
BTC_ANNUAL_DAYS = 365
EQUITY_ANNUAL_DAYS = 252

SPLIT_DATE = "2017-01-01"
ROLLING_WINDOW = 365  # days


def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)


def compute_beta(btc: pd.Series, spy: pd.Series) -> dict:
    common = btc.dropna().index.intersection(spy.dropna().index)
    b = btc.loc[common]
    s = spy.loc[common]
    slope, intercept, r, p, se = scipy_stats.linregress(s.values, b.values)
    return {"beta": slope, "alpha_daily": intercept, "r_squared": r**2, "n": len(common)}


def beta_by_period(returns: pd.DataFrame) -> pd.DataFrame:
    btc = returns["BTC-USD"]
    spy = returns["SPY"]
    split = pd.Timestamp(SPLIT_DATE)

    periods = {
        "Pre-2017 (2014–2016)": (None, split),
        "Post-2017 (2017–2026)": (split, None),
        "Full History": (None, None),
    }
    rows = []
    for label, (start, end) in periods.items():
        b = btc.loc[start:end] if start or end else btc
        s = spy.loc[start:end] if start or end else spy
        res = compute_beta(b, s)
        rows.append({"Period": label, **res})
    df = pd.DataFrame(rows).set_index("Period")
    return df


def rolling_btc_stats(returns: pd.DataFrame) -> pd.DataFrame:
    btc = returns["BTC-USD"].dropna()
    rf_daily = RISK_FREE_RATE / BTC_ANNUAL_DAYS

    roll_ret = btc.rolling(ROLLING_WINDOW).mean() * BTC_ANNUAL_DAYS
    roll_vol = btc.rolling(ROLLING_WINDOW).std() * np.sqrt(BTC_ANNUAL_DAYS)
    roll_sharpe = (roll_ret - RISK_FREE_RATE) / roll_vol

    # Rolling beta vs SPY (align on common trading days)
    spy = returns["SPY"]
    common = btc.index.intersection(spy.dropna().index)
    btc_c = btc.loc[common]
    spy_c = spy.loc[common]

    roll_beta = pd.Series(index=common, dtype=float)
    for i in range(ROLLING_WINDOW, len(common)):
        b_w = btc_c.iloc[i - ROLLING_WINDOW:i]
        s_w = spy_c.iloc[i - ROLLING_WINDOW:i]
        slope, *_ = scipy_stats.linregress(s_w.values, b_w.values)
        roll_beta.iloc[i] = slope

    df = pd.DataFrame({
        "Rolling Ann. Return": roll_ret,
        "Rolling Ann. Volatility": roll_vol,
        "Rolling Sharpe": roll_sharpe,
        "Rolling Beta vs SPY": roll_beta,
    }).dropna(how="all")
    return df


def plot_beta_periods(beta_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    display = beta_df.copy()
    display["beta"] = display["beta"].map("{:.3f}".format)
    display["alpha_daily"] = display["alpha_daily"].map("{:.5f}".format)
    display["r_squared"] = display["r_squared"].map("{:.3f}".format)
    display["n"] = display["n"].astype(str)
    tbl = ax.table(
        cellText=display.values,
        rowLabels=display.index,
        colLabels=["Beta", "Daily Alpha", "R²", "N Days"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)
    ax.set_title("BTC Market Beta vs SPY — Pre/Post 2017", fontsize=11, pad=12)
    plt.tight_layout()
    path = OUT_DIR / "btc_beta_table.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def plot_rolling_stats(roll: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(roll.index, roll["Rolling Ann. Return"] * 100, color="#2196F3", linewidth=1.2)
    axes[0].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[0].set_ylabel("Ann. Return (%)")
    axes[0].set_title("BTC Rolling 1-Year Statistics", fontsize=12)
    axes[0].grid(alpha=0.3)

    axes[1].plot(roll.index, roll["Rolling Ann. Volatility"] * 100, color="#FF5722", linewidth=1.2)
    axes[1].set_ylabel("Ann. Volatility (%)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(roll.index, roll["Rolling Beta vs SPY"], color="#4CAF50", linewidth=1.2)
    axes[2].axhline(1, color="black", linewidth=0.5, linestyle="--", label="Beta=1")
    axes[2].axvline(pd.Timestamp(SPLIT_DATE), color="red", linewidth=1, linestyle=":", label="2017 split")
    axes[2].set_ylabel("Beta vs SPY")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    path = OUT_DIR / "btc_rolling_stats.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def main():
    returns = load_returns()

    print("=== BTC Beta by Period ===")
    beta_df = beta_by_period(returns)
    print(beta_df.round(4).to_string())
    beta_df.to_csv(OUT_DIR / "btc_beta.csv")

    print("\nComputing rolling statistics (this may take ~10 seconds)...")
    roll = rolling_btc_stats(returns)
    roll.to_csv(OUT_DIR / "btc_rolling_stats.csv")

    plot_beta_periods(beta_df)
    plot_rolling_stats(roll)
    print("\nBTC analysis complete.")


if __name__ == "__main__":
    main()
