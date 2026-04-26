"""
Phase 4: Streamlit Dashboard — Bitcoin Portfolio Optimizer
Target user: individual investor with moderate risk tolerance.
"""

from __future__ import annotations

import os
import streamlit as st
import pandas as pd
import numpy as np
import cvxpy as cp
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from sklearn.covariance import LedoitWolf
from typing import Optional

try:
    import anthropic as _anthropic_mod
    anthropic_available = True
except ImportError:
    _anthropic_mod = None  # type: ignore[assignment]
    anthropic_available = False

DATA_DIR = Path(__file__).parent.parent / "data"

RISK_FREE_RATE  = 0.05
BTC_ANNUAL_DAYS = 365
EQ_ANNUAL_DAYS  = 252

ASSET_META = {
    "SPY":     {"label": "US Equity (SPY)",          "class": "Equity"},
    "GLD":     {"label": "Gold (GLD)",                "class": "Commodity"},
    "TLT":     {"label": "LT Treasury (TLT)",         "class": "Fixed Income"},
    "VEU":     {"label": "Intl Equity (VEU)",         "class": "Equity"},
    "BTC-USD": {"label": "Bitcoin (BTC)",             "class": "Crypto"},
    "QAI":     {"label": "Hedge Fund ETF (QAI)",      "class": "Alternative"},
}

# ── helpers ───────────────────────────────────────────────────────────────────

@st.cache_data
def load_returns() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)


def ann_factor(ticker: str) -> int:
    return BTC_ANNUAL_DAYS if ticker == "BTC-USD" else EQ_ANNUAL_DAYS


def build_inputs(returns: pd.DataFrame,
                 shrink: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    common = returns.dropna()
    tickers = list(common.columns)
    af = np.array([ann_factor(t) for t in tickers])
    mu = common.mean().values * af
    if shrink:
        lw = LedoitWolf().fit(common.values)
        daily_cov = lw.covariance_
    else:
        daily_cov = common.cov().values
    Sigma = daily_cov * np.sqrt(np.outer(af, af))
    return mu, Sigma, tickers


def max_sharpe(mu, Sigma, rf=RISK_FREE_RATE,
               btc_cap: Optional[float] = None,
               tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    excess = mu - rf
    if np.all(excess <= 0):
        return np.ones(len(mu)) / len(mu)
    y = cp.Variable(len(mu))
    constraints = [excess @ y == 1, y >= 0]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:
        idx = tickers.index("BTC-USD")
        constraints.append(y[idx] <= btc_cap * cp.sum(y))
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma)), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None
    return np.clip(y.value / y.value.sum(), 0, None)


def max_ret_vol_cap(mu, Sigma, vol_max: float,
                    btc_cap: Optional[float] = None,
                    tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [cp.sum(w) == 1, w >= 0,
                   cp.quad_form(w, Sigma) <= vol_max ** 2]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:
        idx = tickers.index("BTC-USD")
        constraints.append(w[idx] <= btc_cap)
    prob = cp.Problem(cp.Maximize(mu @ w), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return np.clip(w.value, 0, None)


def min_cvar(returns_daily: pd.DataFrame, Sigma: np.ndarray,
             alpha: float = 0.05,
             btc_cap: Optional[float] = None,
             tickers: Optional[list[str]] = None) -> Optional[np.ndarray]:
    """
    Minimise CVaR (Expected Shortfall at level alpha).
    Based on Kajtazi & Moro (2019): Mean-CVaR approach better captures
    crypto tail risk than mean-variance.
    Uses the Rockafellar-Uryasev (2000) LP formulation.
    """
    R = returns_daily.values  # shape (T, n)
    T, n = R.shape
    w = cp.Variable(n)
    z = cp.Variable()       # VaR threshold
    s = cp.Variable(T)      # shortfall per scenario

    cvar = z + (1.0 / (alpha * T)) * cp.sum(s)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        s >= 0,
        s >= -(R @ w) - z,
    ]
    if btc_cap is not None and tickers and "BTC-USD" in tickers:
        idx = tickers.index("BTC-USD")
        constraints.append(w[idx] <= btc_cap)
    prob = cp.Problem(cp.Minimize(cvar), constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return None
    return np.clip(w.value, 0, None)


def compute_cvar(returns_daily: pd.DataFrame, w: np.ndarray,
                 alpha: float = 0.05) -> float:
    """Historical CVaR (95%) for a given weight vector."""
    port_ret = returns_daily.fillna(0).values @ w
    var = np.percentile(port_ret, alpha * 100)
    return float(-port_ret[port_ret <= var].mean())


def portfolio_metrics(w, mu, Sigma, returns_daily: pd.DataFrame,
                      rf=RISK_FREE_RATE) -> dict:
    ret = float(mu @ w)
    vol = float(np.sqrt(w @ Sigma @ w))
    cvar = compute_cvar(returns_daily, w)
    return {"Return": ret, "Volatility": vol, "CVaR_95": cvar,
            "Sharpe": (ret - rf) / vol if vol > 0 else 0.0}


def efficient_frontier(mu, Sigma, n=60,
                       btc_cap=None, tickers=None) -> tuple[list, list]:
    targets = np.linspace(mu.min() * 1.01, mu.max() * 0.99, n)
    vols, rets = [], []
    for t in targets:
        n_a = len(mu)
        w = cp.Variable(n_a)
        constraints = [cp.sum(w) == 1, w >= 0, mu @ w >= t]
        if btc_cap is not None and tickers and "BTC-USD" in tickers:
            idx = tickers.index("BTC-USD")
            constraints.append(w[idx] <= btc_cap)
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            vols.append(float(np.sqrt(w.value @ Sigma @ w.value)) * 100)
            rets.append(float(mu @ w.value) * 100)
    return vols, rets


def backtest_nav(returns: pd.DataFrame, tickers: list[str],
                 weights: np.ndarray) -> pd.Series:
    """Simple buy-and-hold backtest from common start date."""
    r = returns[tickers].dropna()
    port = (r.fillna(0) @ weights)
    return (1 + port).cumprod()


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Bitcoin Portfolio Optimizer",
                   page_icon="📊", layout="wide")

st.title("📊 Bitcoin Portfolio Optimizer")
st.caption("MFFinTech Summer Camp 2026 · Based on Briere et al. (2015), "
           "Platanakis & Urquhart (2020), Ledoit & Wolf (2004)")

returns_all = load_returns()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Portfolio Settings")

    st.subheader("1. Select Assets")
    selected = []
    for ticker, meta in ASSET_META.items():
        default = ticker in ["SPY", "GLD", "TLT", "BTC-USD"]
        if st.checkbox(f"{meta['label']}  [{meta['class']}]",
                       value=default, key=ticker):
            selected.append(ticker)

    if len(selected) < 2:
        st.warning("Please select at least 2 assets.")
        st.stop()

    st.subheader("2. Date Range")
    min_date = returns_all[selected].dropna().index[0].date()
    max_date = returns_all.index[-1].date()
    start_yr = st.slider("Start Year", 2014, 2023, 2017)
    start_date = pd.Timestamp(f"{start_yr}-01-01")

    st.subheader("3. Optimization Goal")
    goal = st.radio("Objective", [
        "Maximize Sharpe Ratio",
        "Maximize Return (Vol constrained)",
        "Minimize CVaR — 95% (Kajtazi & Moro 2019)",
    ])

    vol_limit = None
    cvar_alpha = 0.05
    if goal == "Maximize Return (Vol constrained)":
        vol_limit = st.slider("Max Annualised Volatility (%)", 5, 40, 12) / 100
    elif "CVaR" in goal:
        cvar_alpha = st.slider("CVaR confidence level (%)", 90, 99, 95) / 100
        st.caption("Minimises Expected Shortfall — focuses on worst-case tail losses, "
                   "more appropriate for fat-tailed assets like BTC.")

    st.subheader("4. Bitcoin Constraint")
    use_btc_cap = st.checkbox("Apply BTC allocation cap", value=True,
                              help="Briere et al. (2015) recommend ≤5–10%")
    btc_cap = None
    if use_btc_cap and "BTC-USD" in selected:
        btc_cap = st.slider("Max BTC weight (%)", 1, 30, 10) / 100

    st.subheader("5. Covariance Estimator")
    use_lw = st.checkbox("Ledoit-Wolf shrinkage", value=True,
                         help="Reduces estimation error (Ledoit & Wolf 2004)")

    rf = st.number_input("Risk-Free Rate (%)", value=5.0, step=0.5) / 100

# ── compute ───────────────────────────────────────────────────────────────────

returns = returns_all[selected].loc[start_date:].dropna()

if len(returns) < 60:
    st.error("Not enough data in this date range. Please widen the window.")
    st.stop()

mu, Sigma, tickers = build_inputs(returns, shrink=use_lw)

if goal == "Maximize Sharpe Ratio":
    weights = max_sharpe(mu, Sigma, rf=rf, btc_cap=btc_cap, tickers=tickers)
elif "CVaR" in goal:
    with st.spinner("Running CVaR optimisation (may take ~10s)..."):
        weights = min_cvar(returns, Sigma, alpha=1 - cvar_alpha,
                           btc_cap=btc_cap, tickers=tickers)
else:
    weights = max_ret_vol_cap(mu, Sigma, vol_max=vol_limit,
                              btc_cap=btc_cap, tickers=tickers)

if weights is None:
    st.error("Optimisation failed — try relaxing constraints.")
    st.stop()

metrics = portfolio_metrics(weights, mu, Sigma, returns, rf=rf)

# ── KPI row ───────────────────────────────────────────────────────────────────
st.subheader("Optimal Portfolio")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📈 Ann. Return",    f"{metrics['Return']:.1%}")
c2.metric("📉 Ann. Volatility", f"{metrics['Volatility']:.1%}")
c3.metric("⚡ Sharpe Ratio",   f"{metrics['Sharpe']:.2f}")
c4.metric("⚠️ CVaR (95%)",    f"{metrics['CVaR_95']:.2%}",
          help="Daily Expected Shortfall — avg loss in worst 5% of days")
if "BTC-USD" in tickers:
    btc_w = weights[tickers.index("BTC-USD")]
    c5.metric("₿ BTC Allocation", f"{btc_w:.1%}")

# ── tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🥧 Weights", "📈 Efficient Frontier", "📊 Asset Stats", "📉 Backtest NAV", "💬 AI Assistant"
])

with tab1:
    labels = [ASSET_META[t]["label"] for t in tickers]
    nonzero = [(l, w) for l, w in zip(labels, weights) if w > 0.002]
    if nonzero:
        ls, ws = zip(*nonzero)
        fig = go.Figure(go.Pie(labels=ls, values=ws, hole=0.35,
                               textinfo="label+percent"))
        fig.update_layout(title="Optimal Portfolio Weights",
                          height=420, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    weight_df = pd.DataFrame({
        "Asset": [ASSET_META[t]["label"] for t in tickers],
        "Ticker": tickers,
        "Weight": [f"{w:.1%}" for w in weights],
    })
    st.dataframe(weight_df, use_container_width=True, hide_index=True)

with tab2:
    with st.spinner("Computing efficient frontier..."):
        vols_f, rets_f = efficient_frontier(mu, Sigma, btc_cap=btc_cap,
                                            tickers=tickers)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vols_f, y=rets_f, mode="lines",
                             name="Efficient Frontier",
                             line=dict(color="#1565C0", width=2)))
    # Optimal point
    opt_v = metrics["Volatility"] * 100
    opt_r = metrics["Return"] * 100
    fig.add_trace(go.Scatter(x=[opt_v], y=[opt_r], mode="markers",
                             name="Optimal Portfolio",
                             marker=dict(color="red", size=12, symbol="star")))
    # Individual assets
    for i, t in enumerate(tickers):
        a_vol = np.sqrt(Sigma[i, i]) * 100
        a_ret = mu[i] * 100
        fig.add_trace(go.Scatter(x=[a_vol], y=[a_ret], mode="markers+text",
                                 text=[ASSET_META[t]["label"]],
                                 textposition="top right",
                                 marker=dict(size=8), showlegend=False))
    if vol_limit:
        fig.add_vline(x=vol_limit * 100, line_dash="dash",
                      line_color="orange",
                      annotation_text=f"Vol limit {vol_limit:.0%}")
    fig.update_layout(xaxis_title="Annualised Volatility (%)",
                      yaxis_title="Annualised Return (%)",
                      title="Efficient Frontier", height=500)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    rows = []
    for i, t in enumerate(tickers):
        n = BTC_ANNUAL_DAYS if t == "BTC-USD" else EQ_ANNUAL_DAYS
        s = returns[t].dropna()
        ann_r = s.mean() * n
        ann_v = s.std() * np.sqrt(n)
        sr = (ann_r - rf) / ann_v if ann_v > 0 else 0
        cum = (1 + s).cumprod()
        mdd = ((cum - cum.cummax()) / cum.cummax()).min()
        rows.append({"Asset": ASSET_META[t]["label"],
                     "Ann. Return": f"{ann_r:.1%}",
                     "Ann. Volatility": f"{ann_v:.1%}",
                     "Sharpe": f"{sr:.2f}",
                     "Max Drawdown": f"{mdd:.1%}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    corr = returns.rename(columns={t: ASSET_META[t]["label"] for t in tickers}).corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn",
                    zmin=-1, zmax=1, title="Correlation Matrix",
                    height=420)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    nav = backtest_nav(returns_all, tickers, weights)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nav.index, y=nav.values, mode="lines",
                             name="Optimal Portfolio",
                             line=dict(color="#1565C0", width=2)))
    # 60/40 benchmark if SPY and TLT in universe
    if "SPY" in returns_all.columns and "TLT" in returns_all.columns:
        bm_ret = returns_all[["SPY", "TLT"]].loc[nav.index].fillna(0)
        bm_nav = (1 + bm_ret @ np.array([0.6, 0.4])).cumprod()
        fig.add_trace(go.Scatter(x=bm_nav.index, y=bm_nav.values,
                                 mode="lines", name="60/40 Benchmark",
                                 line=dict(color="orange", dash="dash")))
    fig.update_layout(title="Historical NAV (buy-and-hold with optimal weights)",
                      yaxis_title="Growth of $1", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.caption("⚠️ This is an in-sample backtest using the full historical period. "
               "See walk_forward.py for out-of-sample walk-forward results.")

with tab5:
    st.subheader("💬 AI Portfolio Assistant")
    st.caption("Ask questions about your portfolio, optimization methods, or crypto investment concepts.")

    if not anthropic_available:
        st.error("anthropic package not installed. Run: `pip install anthropic`")
        st.stop()

    # API key: try st.secrets first, then env var, then manual input
    api_key = (
        st.secrets.get("ANTHROPIC_API_KEY", "")
        if hasattr(st, "secrets") and "ANTHROPIC_API_KEY" in st.secrets
        else os.environ.get("ANTHROPIC_API_KEY", "")
    )
    if not api_key:
        api_key = st.text_input(
            "Enter your Anthropic API Key",
            type="password",
            help="Get one at https://console.anthropic.com — or set ANTHROPIC_API_KEY env var",
        )
    if not api_key:
        st.info("Please enter an API key to start chatting.")
        st.stop()

    # Build portfolio context for the system prompt
    weight_lines = "\n".join(
        f"  - {ASSET_META[t]['label']} ({t}): {w:.1%}"
        for t, w in zip(tickers, weights)
    )
    system_prompt = f"""You are a quantitative finance assistant integrated into a Bitcoin Portfolio Optimizer dashboard.

Current portfolio snapshot:
- Optimization objective: {goal}
- Selected assets: {', '.join(ASSET_META[t]['label'] for t in tickers)}
- Optimal weights:
{weight_lines}
- Annualised return: {metrics['Return']:.2%}
- Annualised volatility: {metrics['Volatility']:.2%}
- Sharpe ratio: {metrics['Sharpe']:.2f}
- CVaR 95%: {metrics['CVaR_95']:.2%}
- Risk-free rate used: {rf:.2%}
- BTC cap applied: {f"{btc_cap:.0%}" if btc_cap else "none"}
- Covariance estimator: {"Ledoit-Wolf shrinkage" if use_lw else "sample covariance"}

Answer questions about this portfolio, portfolio theory, crypto investing, and risk management.
Be concise, precise, and cite academic references (Briere et al. 2015, Platanakis & Urquhart 2020, etc.) when relevant.
If asked about figures not in the snapshot, say you don't have that data rather than guessing."""

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Render conversation history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your portfolio…"):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                client = _anthropic_mod.Anthropic(api_key=api_key)
                response = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=1024,
                    system=system_prompt,
                    messages=st.session_state.chat_history,
                )
                reply = response.content[0].text
            st.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()
