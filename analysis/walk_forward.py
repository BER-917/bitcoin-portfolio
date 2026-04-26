"""
Phase 3b: Walk-Forward Backtest (v2 — with Ledoit-Wolf shrinkage & BTC cap).

Methodology based on:
  - Briere, Oosterlinck & Szafarz (2015): modest BTC allocation (1-5%) improves Sharpe
  - Platanakis & Urquhart (2020): robust out-of-sample gains from BTC across strategies
  - Kajtazi & Moro (2019): Mean-CVaR better captures crypto tail risk
  - Ledoit & Wolf (2004): shrinkage covariance reduces estimation error → better OOS performance

Key improvements over v1:
  - Ledoit-Wolf shrinkage on covariance matrix (sklearn)
  - BTC allocation hard cap at 10% (literature-backed conservative stance)
  - Added "LW Sharpe + BTC cap" strategy as recommended allocation

Logic:
  - Training window: 3 years (rolling)
  - Rebalance: every 12 months
  - First rebalance date: 2017-01-01

Outputs: wf_nav.png, wf_weights.png, wf_summary.csv
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from typing import Optional
from sklearn.covariance import LedoitWolf

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR  = Path(__file__).parent.parent / "data"

RISK_FREE_RATE  = 0.05
BTC_ANNUAL_DAYS = 365
EQ_ANNUAL_DAYS  = 252
TRAIN_YEARS     = 3
REBAL_MONTHS    = 12
VOL_LIMIT       = 0.12
BTC_CAP         = 0.10   # Briere et al. (2015): 1-5%; we use 10% as upper bound

ASSET_LABELS = {
    "SPY":     "US Equity",
    "GLD":     "Gold",
    "TLT":     "LT Treasury",
    "VEU":     "Intl Equity",
    "BTC-USD": "Bitcoin",
    "QAI":     "Hedge Fund ETF",
}

COLORS = {
    "Max Sharpe (w/ BTC)":        "#1565C0",
    "LW Sharpe + BTC ≤10%":       "#00ACC1",   # recommended strategy
    "Max Sharpe (w/o BTC)":       "#C62828",
    "Vol ≤ 12% (w/ BTC)":         "#2E7D32",
    "Equal Weight":               "#F57F17",
    "60/40 SPY/TLT":              "#6A1B9A",
}

# ── data ──────────────────────────────────────────────────────────────────────

def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)


# ── optimisers (same as optimization.py, self-contained) ─────────────────────

def _ann_factors(tickers: list[str]) -> np.ndarray:
    return np.array([BTC_ANNUAL_DAYS if t == "BTC-USD" else EQ_ANNUAL_DAYS
                     for t in tickers])


def _build_inputs(window: pd.DataFrame,
                  shrink: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Build annualised mu and Sigma.
    shrink=True uses Ledoit-Wolf shrinkage (Ledoit & Wolf 2004) to reduce
    estimation error in the covariance matrix — key for out-of-sample stability.
    """
    af = _ann_factors(list(window.columns))
    mu = window.mean().values * af
    if shrink:
        lw = LedoitWolf().fit(window.values)
        daily_cov = lw.covariance_
    else:
        daily_cov = window.cov().values
    Sigma = daily_cov * np.sqrt(np.outer(af, af))
    return mu, Sigma


def _max_sharpe(mu: np.ndarray, Sigma: np.ndarray,
                rf: float = RISK_FREE_RATE) -> Optional[np.ndarray]:
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    y = cp.Variable(len(mu))
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(y, Sigma)),
        [excess @ y == 1, y >= 0],
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None
    w = y.value / y.value.sum()
    return np.clip(w, 0, None)


def _max_ret_vol_cap(mu: np.ndarray, Sigma: np.ndarray,
                     vol_max: float) -> Optional[np.ndarray]:
    n = len(mu)
    w = cp.Variable(n)
    prob = cp.Problem(
        cp.Maximize(mu @ w),
        [cp.sum(w) == 1, w >= 0, cp.quad_form(w, Sigma) <= vol_max ** 2],
    )
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return np.clip(w.value, 0, None)


def _max_sharpe_btc_cap(mu: np.ndarray, Sigma: np.ndarray,
                         tickers: list[str],
                         rf: float = RISK_FREE_RATE,
                         btc_cap: float = BTC_CAP) -> Optional[np.ndarray]:
    """
    Max Sharpe with a hard cap on BTC weight (Briere et al. 2015 recommend ≤5%;
    we use 10% as a conservative upper bound giving benefit of doubt to crypto).
    Uses Ledoit-Wolf Sigma — call _build_inputs(w, shrink=True) upstream.
    """
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    n = len(mu)
    y = cp.Variable(n)
    constraints = [excess @ y == 1, y >= 0]
    if "BTC-USD" in tickers:
        btc_idx = tickers.index("BTC-USD")
        constraints.append(y[btc_idx] <= btc_cap * cp.sum(y))
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None
    w = y.value / y.value.sum()
    return np.clip(w, 0, None)


# ── walk-forward engine ───────────────────────────────────────────────────────

def _rebalance_dates(index: pd.DatetimeIndex,
                     first: str, freq: str = "YS") -> list[pd.Timestamp]:
    """Return all rebalance dates >= first that exist in index."""
    rng = pd.date_range(start=first, end=index[-1], freq=freq)
    dates = []
    for d in rng:
        # nearest available trading day on or after d
        later = index[index >= d]
        if len(later):
            dates.append(later[0])
    return sorted(set(dates))


def run_strategy(returns: pd.DataFrame,
                 tickers: list[str],
                 strategy_fn,
                 first_rebal: str = "2017-01-01") -> tuple[pd.Series, pd.DataFrame]:
    """
    Returns:
        nav   : daily NAV series (starts at 1.0)
        allocs: DataFrame of weights at each rebalance date
    """
    rets = returns[tickers].copy()
    rebal_dates = _rebalance_dates(rets.index, first_rebal)

    weights = None
    nav_vals: list[float] = []
    nav_idx:  list[pd.Timestamp] = []
    alloc_records: list[dict] = []

    for i, date in enumerate(rebal_dates):
        # Training window: [date - TRAIN_YEARS, date)
        train_end   = rets.index[rets.index < date][-1]
        train_start = train_end - pd.DateOffset(years=TRAIN_YEARS)
        window = rets.loc[train_start:train_end].dropna()

        if len(window) < 100:
            continue

        new_weights = strategy_fn(window)
        if new_weights is None:
            new_weights = np.ones(len(tickers)) / len(tickers)
        weights = new_weights

        alloc_records.append({"date": date,
                               **dict(zip(tickers, weights))})

        # Hold period: [date, next_rebal_date) or end of data
        hold_end = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else rets.index[-1]
        hold = rets.loc[date:hold_end].iloc[:-1] if i + 1 < len(rebal_dates) \
               else rets.loc[date:]

        # Fill NaN returns with 0 (asset not trading that day)
        hold = hold.fillna(0)
        port_ret = hold[tickers].values @ weights
        start_val = nav_vals[-1] if nav_vals else 1.0
        cum = start_val * np.cumprod(1 + port_ret)
        nav_vals.extend(cum.tolist())
        nav_idx.extend(hold.index.tolist())

    nav = pd.Series(nav_vals, index=nav_idx)
    nav = nav[~nav.index.duplicated(keep="last")]
    allocs = pd.DataFrame(alloc_records).set_index("date") if alloc_records else pd.DataFrame()
    return nav, allocs


# ── summary metrics ───────────────────────────────────────────────────────────

def _metrics(nav: pd.Series) -> dict:
    daily_ret = nav.pct_change().dropna()
    n_days = len(daily_ret)
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (365 / n_days) - 1
    ann_vol = daily_ret.std() * np.sqrt(252)
    sharpe  = (ann_ret - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else np.nan
    roll_max = nav.cummax()
    max_dd   = ((nav - roll_max) / roll_max).min()
    return {"Ann. Return": ann_ret, "Ann. Vol": ann_vol,
            "Sharpe": sharpe, "Max Drawdown": max_dd,
            "Start": nav.index[0].date(), "End": nav.index[-1].date()}


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_nav(navs: dict[str, pd.Series]):
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, nav in navs.items():
        ax.plot(nav.index, nav.values,
                label=name, color=COLORS.get(name), linewidth=1.6)
    ax.set_title("Walk-Forward Backtest — Portfolio NAV (2017–2026)", fontsize=12)
    ax.set_ylabel("Growth of $1 (out-of-sample)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / "wf_nav.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


def plot_btc_allocation(allocs_with: pd.DataFrame, allocs_without: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for ax, (allocs, title) in zip(axes, [
        (allocs_with,    "Max Sharpe (w/ BTC) — Rolling Weights"),
        (allocs_without, "Max Sharpe (w/o BTC) — Rolling Weights"),
    ]):
        cols = [c for c in allocs.columns if c in ASSET_LABELS]
        labels = [ASSET_LABELS[c] for c in cols]
        ax.stackplot(allocs.index,
                     [allocs[c].values for c in cols],
                     labels=labels, alpha=0.8)
        ax.set_ylabel("Weight")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=7, ncol=3)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    path = OUT_DIR / "wf_weights.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


def plot_summary_table(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.axis("off")
    disp = summary.copy()
    for col in ["Ann. Return", "Ann. Vol", "Max Drawdown"]:
        disp[col] = disp[col].map("{:.1%}".format)
    disp["Sharpe"] = disp["Sharpe"].map("{:.2f}".format)
    tbl = ax.table(cellText=disp[["Ann. Return", "Ann. Vol", "Sharpe", "Max Drawdown"]].values,
                   rowLabels=disp.index,
                   colLabels=["Ann. Return", "Ann. Vol", "Sharpe", "Max Drawdown"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    ax.set_title("Walk-Forward Out-of-Sample Performance (2017–2026)", fontsize=11, pad=12)
    plt.tight_layout()
    path = OUT_DIR / "wf_summary_table.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    returns = load_returns()
    all_tickers  = [c for c in returns.columns]
    no_btc_tickers = [c for c in all_tickers if c != "BTC-USD"]

    strategies = {
        # Unconstrained max Sharpe — high BTC, high vol (baseline)
        "Max Sharpe (w/ BTC)": (
            all_tickers,
            lambda w: _max_sharpe(*_build_inputs(w)),
        ),
        # RECOMMENDED: Ledoit-Wolf shrinkage + BTC capped at 10%
        # Theory: Ledoit & Wolf (2004) shrinkage reduces OOS estimation error;
        #         Briere et al. (2015) support modest BTC allocation ≤5-10%
        "LW Sharpe + BTC ≤10%": (
            all_tickers,
            lambda w: _max_sharpe_btc_cap(
                *_build_inputs(w, shrink=True), tickers=list(w.columns)
            ),
        ),
        "Max Sharpe (w/o BTC)": (
            no_btc_tickers,
            lambda w: _max_sharpe(*_build_inputs(w)),
        ),
        "Vol ≤ 12% (w/ BTC)": (
            all_tickers,
            lambda w: _max_ret_vol_cap(*_build_inputs(w), vol_max=VOL_LIMIT),
        ),
        "Equal Weight": (
            all_tickers,
            lambda w: np.ones(len(all_tickers)) / len(all_tickers),
        ),
        "60/40 SPY/TLT": (
            ["SPY", "TLT"],
            lambda w: np.array([0.60, 0.40]),
        ),
    }

    navs:   dict[str, pd.Series]    = {}
    allocs: dict[str, pd.DataFrame] = {}

    for name, (tickers, fn) in strategies.items():
        print(f"Running: {name} ...", end=" ", flush=True)
        nav, alloc = run_strategy(returns, tickers, fn)
        navs[name]   = nav
        allocs[name] = alloc
        print(f"done  ({nav.index[0].date()} → {nav.index[-1].date()}, "
              f"final NAV={nav.iloc[-1]:.2f})")

    # Summary table
    rows = {name: _metrics(nav) for name, nav in navs.items()}
    summary = pd.DataFrame(rows).T
    summary.to_csv(OUT_DIR / "wf_summary.csv")
    print("\n=== Walk-Forward Out-of-Sample Results ===")
    print(summary[["Ann. Return", "Ann. Vol", "Sharpe", "Max Drawdown"]].round(3).to_string())

    # Charts
    plot_nav(navs)
    plot_btc_allocation(allocs["Max Sharpe (w/ BTC)"], allocs["Max Sharpe (w/o BTC)"])
    plot_summary_table(summary)

    print("\nWalk-forward backtest complete.")


if __name__ == "__main__":
    main()
