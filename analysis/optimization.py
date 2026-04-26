"""
Phase 3: Mean-Variance Portfolio Optimization using cvxpy.
Supports: Max Sharpe, Vol-constrained, CVaR-constrained.
Outputs: efficient frontier charts, weight tables, with/without BTC comparison.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "data"

RISK_FREE_RATE = 0.05
BTC_ANNUAL_DAYS = 365
EQUITY_ANNUAL_DAYS = 252
CVAR_ALPHA = 0.05  # 95% CVaR

ASSET_LABELS = {
    "SPY": "US Equity",
    "GLD": "Gold",
    "TLT": "LT Treasury",
    "VEU": "Intl Equity",
    "BTC-USD": "Bitcoin",
    "QAI": "Hedge Fund ETF",
}

# ── helpers ──────────────────────────────────────────────────────────────────

def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)


def build_inputs(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute annualised mean returns and covariance on common date range."""
    common = returns.dropna()
    tickers = list(common.columns)

    # Mixed annualisation: BTC=365, others=252
    ann_factors = np.array([
        BTC_ANNUAL_DAYS if t == "BTC-USD" else EQUITY_ANNUAL_DAYS
        for t in tickers
    ])
    mu = common.mean().values * ann_factors

    # Covariance: annualise using geometric mean of the two assets' factors
    daily_cov = common.cov().values
    factor_matrix = np.sqrt(np.outer(ann_factors, ann_factors))
    Sigma = daily_cov * factor_matrix

    return mu, Sigma, tickers


# ── optimisers ────────────────────────────────────────────────────────────────

def max_sharpe(mu, Sigma, rf=RISK_FREE_RATE) -> np.ndarray:
    """
    Maximise Sharpe via the Markowitz-Tobin trick:
    minimise w^T Sigma w  s.t. (mu - rf)^T w = 1, w >= 0
    then normalise.
    """
    n = len(mu)
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(n) / n  # fallback: equal weight

    y = cp.Variable(n)
    constraints = [
        excess @ y == 1,
        y >= 0,
    ]
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return np.ones(n) / n
    w = y.value / y.value.sum()
    return w


def min_vol_target_return(mu, Sigma, target_ret: float) -> np.ndarray | None:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [cp.sum(w) == 1, w >= 0, mu @ w >= target_ret]
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return w.value


def max_ret_vol_constrained(mu, Sigma, vol_max: float) -> np.ndarray | None:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        cp.quad_form(w, Sigma) <= vol_max ** 2,
    ]
    prob = cp.Problem(cp.Maximize(mu @ w), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return w.value


def min_vol_cvar_constrained(mu, Sigma, returns_daily: pd.DataFrame,
                              cvar_limit: float, alpha=CVAR_ALPHA) -> np.ndarray | None:
    """Minimise volatility subject to CVaR (Expected Shortfall) <= cvar_limit."""
    common = returns_daily.dropna()
    R = common.values  # shape (T, n)
    T, n = R.shape

    w = cp.Variable(n)
    z = cp.Variable()        # VaR threshold
    s = cp.Variable(T)       # shortfall variables

    portfolio_ret = R @ w
    cvar = z + (1 / (alpha * T)) * cp.sum(s)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        s >= 0,
        s >= -portfolio_ret - z,
        cvar <= cvar_limit,
    ]
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return w.value


# ── efficient frontier ────────────────────────────────────────────────────────

def efficient_frontier(mu, Sigma, n_points=60) -> tuple[np.ndarray, np.ndarray]:
    mu_min = mu.min()
    mu_max = mu.max()
    targets = np.linspace(mu_min * 1.01, mu_max * 0.99, n_points)
    vols, rets = [], []
    for t in targets:
        w = min_vol_target_return(mu, Sigma, t)
        if w is not None:
            vol = np.sqrt(w @ Sigma @ w)
            ret = mu @ w
            vols.append(vol)
            rets.append(ret)
    return np.array(vols), np.array(rets)


# ── portfolio metrics ─────────────────────────────────────────────────────────

def portfolio_metrics(w, mu, Sigma, rf=RISK_FREE_RATE) -> dict:
    ret = float(mu @ w)
    vol = float(np.sqrt(w @ Sigma @ w))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return {"Return": ret, "Volatility": vol, "Sharpe": sharpe}


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_efficient_frontier_comparison(mu_all, Sigma_all, tickers_all,
                                        mu_no, Sigma_no, tickers_no,
                                        returns_all: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Frontiers
    vols_all, rets_all = efficient_frontier(mu_all, Sigma_all)
    vols_no,  rets_no  = efficient_frontier(mu_no,  Sigma_no)
    ax.plot(vols_all * 100, rets_all * 100, "b-",  linewidth=2, label="With BTC")
    ax.plot(vols_no  * 100, rets_no  * 100, "r--", linewidth=2, label="Without BTC")

    # Max Sharpe portfolios
    for mu_v, Sigma_v, tickers_v, color, label in [
        (mu_all, Sigma_all, tickers_all, "blue",  "Max Sharpe (w/ BTC)"),
        (mu_no,  Sigma_no,  tickers_no,  "red",   "Max Sharpe (w/o BTC)"),
    ]:
        w = max_sharpe(mu_v, Sigma_v)
        m = portfolio_metrics(w, mu_v, Sigma_v)
        ax.scatter(m["Volatility"] * 100, m["Return"] * 100,
                   color=color, s=120, zorder=5, marker="*", label=label)

    # Individual assets
    for i, t in enumerate(tickers_all):
        ax.scatter(np.sqrt(Sigma_all[i, i]) * 100, mu_all[i] * 100,
                   s=50, alpha=0.7, zorder=4)
        ax.annotate(ASSET_LABELS.get(t, t),
                    (np.sqrt(Sigma_all[i, i]) * 100, mu_all[i] * 100),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)

    # Vol constraint lines
    ax.axvline(10, color="gray", linestyle=":", linewidth=1, alpha=0.7, label="10% vol limit")
    ax.axvline(15, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="15% vol limit")

    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Annualised Return (%)")
    ax.set_title("Efficient Frontier: With vs Without Bitcoin", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / "efficient_frontier.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


def plot_weights(weights_dict: dict, title: str, filename: str):
    fig, axes = plt.subplots(1, len(weights_dict), figsize=(5 * len(weights_dict), 5))
    if len(weights_dict) == 1:
        axes = [axes]
    for ax, (label, (w, tickers)) in zip(axes, weights_dict.items()):
        labels = [ASSET_LABELS.get(t, t) for t in tickers]
        nonzero = [(l, v) for l, v in zip(labels, w) if v > 0.005]
        if nonzero:
            ls, vs = zip(*nonzero)
            ax.pie(vs, labels=ls, autopct="%1.1f%%", startangle=90,
                   textprops={"fontsize": 9})
        ax.set_title(label, fontsize=10)
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    path = OUT_DIR / filename
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


def print_results_table(results: dict):
    rows = []
    for label, (w, tickers, metrics) in results.items():
        row = {"Strategy": label}
        row.update({ASSET_LABELS.get(t, t): f"{v:.1%}" for t, v in zip(tickers, w)})
        row["Return"] = f"{metrics['Return']:.1%}"
        row["Vol"] = f"{metrics['Volatility']:.1%}"
        row["Sharpe"] = f"{metrics['Sharpe']:.2f}"
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Strategy")
    print(df.to_string())
    df.to_csv(OUT_DIR / "optimization_results.csv")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    returns = load_returns()

    # Full universe (with BTC)
    mu_all, Sigma_all, tickers_all = build_inputs(returns)

    # Universe without BTC
    returns_no = returns.drop(columns=["BTC-USD"])
    mu_no, Sigma_no, tickers_no = build_inputs(returns_no)

    print("=== Optimisation Results ===\n")

    results = {}

    # 1. Max Sharpe — with BTC
    w = max_sharpe(mu_all, Sigma_all)
    results["Max Sharpe (w/ BTC)"] = (w, tickers_all, portfolio_metrics(w, mu_all, Sigma_all))

    # 2. Max Sharpe — without BTC
    w = max_sharpe(mu_no, Sigma_no)
    results["Max Sharpe (w/o BTC)"] = (w, tickers_no, portfolio_metrics(w, mu_no, Sigma_no))

    # 3. Vol ≤ 10% — with BTC
    w = max_ret_vol_constrained(mu_all, Sigma_all, vol_max=0.10)
    if w is not None:
        results["Vol ≤ 10% (w/ BTC)"] = (w, tickers_all, portfolio_metrics(w, mu_all, Sigma_all))

    # 4. Vol ≤ 15% — with BTC
    w = max_ret_vol_constrained(mu_all, Sigma_all, vol_max=0.15)
    if w is not None:
        results["Vol ≤ 15% (w/ BTC)"] = (w, tickers_all, portfolio_metrics(w, mu_all, Sigma_all))

    # 5. CVaR ≤ 3% daily ES — with BTC
    w = min_vol_cvar_constrained(mu_all, Sigma_all, returns.dropna(), cvar_limit=0.03)
    if w is not None:
        results["CVaR ≤ 3% (w/ BTC)"] = (w, tickers_all, portfolio_metrics(w, mu_all, Sigma_all))

    print_results_table(results)

    # Efficient frontier comparison chart
    plot_efficient_frontier_comparison(mu_all, Sigma_all, tickers_all,
                                        mu_no, Sigma_no, tickers_no, returns)

    # Weight pie charts
    pie_with = {k: (v[0], v[1]) for k, v in results.items() if "w/ BTC" in k}
    pie_without = {k: (v[0], v[1]) for k, v in results.items() if "w/o BTC" in k}
    plot_weights(pie_with, "Optimal Weights — With Bitcoin", "weights_with_btc.png")
    plot_weights(pie_without, "Optimal Weights — Without Bitcoin", "weights_without_btc.png")

    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
