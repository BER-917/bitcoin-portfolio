# MFFinTech Summer Camp 2026 — Bitcoin Portfolio Project
## Full Pipeline Results Summary

> **Problem**: How much Bitcoin should an individual investor hold in their portfolio?
> **Approach**: Quantitative analysis (A) + Interactive Dashboard (B)
> **Data**: 2010–2026 | **Python** | Walk-Forward out-of-sample validation

---

## Project Structure

```
bitcoin_portfolio/
├── analysis/
│   ├── download_data.py       # Phase 1: Data collection
│   ├── asset_stats.py         # Phase 2: Statistical analysis
│   ├── bitcoin_analysis.py    # Phase 2: BTC-specific analysis
│   ├── optimization.py        # Phase 3: Full-sample optimization
│   └── walk_forward.py        # Phase 3b: Walk-forward backtest
├── dashboard/
│   └── app.py                 # Phase 4: Streamlit dashboard
├── data/                      # All CSV outputs + PNG charts
├── papers/                    # Downloaded academic references
└── requirements.txt
```

**Run dashboard**: `D:/Anaconda3/envs/GPU/python.exe -m streamlit run dashboard/app.py`
> ⚠️ Note: Do NOT name any file `statistics.py` — conflicts with Python built-in module.

---

## Phase 1 — Data Collection

**Script**: `analysis/download_data.py`

| Asset | Class | Start Date | Trading Days/yr |
|-------|-------|-----------|----------------|
| SPY | US Large Cap Equity | 2010-01-04 | 252 |
| GLD | Gold | 2010-01-04 | 252 |
| TLT | LT US Treasury | 2010-01-04 | 252 |
| VEU | International Equity (ex-US) | 2010-01-04 | 252 |
| BTC-USD | Bitcoin | **2014-09-17** | **365** |
| QAI | Hedge Fund Replication ETF | 2010-01-04 | 252 |

- Source: Yahoo Finance via `yfinance`
- BTC data available from Sep 2014 only (pre-2014 rows are NaN, not filled)
- Outputs: `data/prices.csv`, `data/returns.csv`

---

## Phase 2 — Statistical Analysis

**Scripts**: `analysis/asset_stats.py`, `analysis/bitcoin_analysis.py`

### 2.1 Per-Asset Summary (Full History, RF = 5%)

| Asset | Ann. Return | Ann. Volatility | Sharpe Ratio | Max Drawdown |
|-------|------------|----------------|-------------|-------------|
| **Bitcoin (BTC)** | **66.6%** | **66.9%** | **0.92** | **-83.4%** |
| US Equity (SPY) | 11.0% | 14.9% | 0.40 | -33.7% |
| Gold (GLD) | 7.6% | 14.4% | 0.18 | -45.6% |
| Intl Equity (VEU) | 6.3% | 15.8% | 0.08 | -35.0% |
| LT Treasury (TLT) | 2.9% | 13.1% | -0.16 | -48.4% |
| Hedge Fund ETF (QAI) | 2.4% | 5.4% | -0.48 | -14.9% |

> BTC uses 365-day annualisation; all others use 252 days.

### 2.2 Correlation Matrix (Common Date Range: 2014–2026)

| | BTC | GLD | QAI | SPY | TLT | VEU |
|--|-----|-----|-----|-----|-----|-----|
| **BTC** | 1.00 | 0.08 | 0.22 | **0.21** | -0.01 | 0.20 |
| GLD | 0.08 | 1.00 | 0.22 | 0.05 | 0.26 | 0.18 |
| SPY | 0.21 | 0.05 | 0.81 | 1.00 | -0.18 | 0.85 |
| TLT | -0.01 | 0.26 | 0.01 | -0.18 | 1.00 | -0.15 |

**Key finding**: BTC has relatively low correlation with equities (0.21) and near-zero with bonds (-0.01), supporting diversification — but this has changed over time (see §2.3).

### 2.3 Bitcoin Beta Analysis (vs SPY)

| Period | Beta | R² | Interpretation |
|--------|------|-----|---------------|
| Pre-2017 (2014–2016) | **-0.08** | 0.0004 | Essentially uncorrelated with equities |
| Post-2017 (2017–2026) | **+0.94** | 0.063 | Increasingly equity-like |
| Full History | 0.80 | 0.045 | Dominated by post-2017 period |

> **Implication**: The "BTC as diversifier" argument was much stronger before 2017. Post-2017 BTC behaves more like a high-beta equity asset. Using only recent data may overstate its diversification benefit.

---

## Phase 3 — Portfolio Optimization (Full-Sample, In-Sample)

**Script**: `analysis/optimization.py`
**Method**: Markowitz Mean-Variance via `cvxpy` (CLARABEL solver)

### 3.1 Optimal Allocations

| Strategy | BTC | Gold | SPY | TLT | VEU | QAI | Ann. Return | Volatility | Sharpe |
|----------|-----|------|-----|-----|-----|-----|------------|-----------|--------|
| Max Sharpe (w/ BTC) | 34.5% | 41.8% | 23.7% | 0% | 0% | 0% | 29.0% | 25.2% | **0.95** |
| Max Sharpe (w/o BTC) | — | 29.1% | 70.9% | 0% | 0% | 0% | 10.0% | 11.6% | 0.43 |
| Vol ≤ 10% (w/ BTC) | 8.6% | 35.1% | 26.9% | 12.5% | 0% | 16.8% | 12.0% | 10.0% | 0.70 |
| Vol ≤ 15% (w/ BTC) | 16.3% | 48.9% | 34.8% | 0% | 0% | 0% | 18.6% | 15.0% | 0.90 |
| CVaR ≤ 3% (w/ BTC) | 0% | 2.0% | 0% | 13.4% | 0% | 84.7% | 2.2% | 4.6% | -0.61 |

> ⚠️ These are **in-sample** results — the optimizer has access to the full history. See Phase 3b for out-of-sample validation.

---

## Phase 3b — Walk-Forward Backtest (Out-of-Sample)

**Script**: `analysis/walk_forward.py`

### Setup
- **Training window**: 3 years (rolling)
- **Rebalance frequency**: Annually
- **Test period**: 2017–2026 (out-of-sample)
- **First rebalance**: 2017-01-01 (requires 3y BTC data from Sep 2014)

### Methodology Improvements (Theory-Backed)

| Improvement | Source |
|------------|--------|
| **Ledoit-Wolf shrinkage** on covariance matrix | Ledoit & Wolf (2004) — reduces OOS estimation error |
| **BTC allocation cap ≤ 10%** | Briere et al. (2015) — recommend 1–5%; 10% as upper bound |
| **CVaR constraint option** | Kajtazi & Moro (2019) — Mean-CVaR better for fat-tailed assets |

### Out-of-Sample Results (2017–2026)

| Strategy | Ann. Return | Ann. Vol | Sharpe | Max Drawdown | Final NAV ($1→) |
|----------|------------|---------|--------|-------------|----------------|
| Max Sharpe (w/ BTC) — unconstrained | 56.5% | 33.0% | 1.56 | **-60.1%** | $66.11 |
| **LW Sharpe + BTC ≤ 10% (recommended)** | **21.1%** | **12.1%** | **1.33** | **-32.3%** | **$5.96** |
| Vol ≤ 12% (w/ BTC) | 22.9% | 13.1% | 1.37 | -33.8% | $6.87 |
| Equal Weight | 20.3% | 12.8% | 1.19 | -32.5% | $5.60 |
| Max Sharpe (w/o BTC) | 16.1% | 12.3% | 0.90 | -26.0% | $4.00 |
| 60/40 SPY/TLT (classic benchmark) | 9.3% | 9.7% | 0.45 | -27.2% | $2.30 |

### Key Findings

1. **BTC adds value out-of-sample**: Even constrained to ≤10%, strategies with BTC outperform no-BTC strategies (Sharpe 1.33 vs 0.90).
2. **Unconstrained BTC is dangerous**: Max Sharpe without BTC cap achieves 1.56 Sharpe but -60% max drawdown — unacceptable for most investors.
3. **Ledoit-Wolf matters**: Shrinkage reduces max drawdown from -60% to -32% while keeping Sharpe above 1.3.
4. **60/40 is clearly dominated**: Our recommended strategy delivers 2.3× the Sharpe ratio and $5.96 vs $2.30 final NAV.

---

## Phase 4 — Interactive Dashboard

**Script**: `dashboard/app.py`
**Run**: `D:/Anaconda3/envs/GPU/python.exe -m streamlit run dashboard/app.py`
**Access**: http://localhost:8501

### Features

| Feature | Theory Basis |
|---------|-------------|
| Asset selection (6 assets) | — |
| Date range slider (2014–2023) | — |
| **Maximize Sharpe** optimization | Markowitz (1952) |
| **Vol-constrained** optimization | Platanakis & Urquhart (2020) |
| **Minimize CVaR (95%)** optimization | Kajtazi & Moro (2019) |
| **Ledoit-Wolf shrinkage** toggle | Ledoit & Wolf (2004) |
| **BTC allocation cap** slider | Briere et al. (2015) |
| KPI panel: Return / Vol / Sharpe / **CVaR / BTC%** | — |
| Efficient frontier (Plotly interactive) | — |
| Correlation heatmap | — |
| Historical NAV vs 60/40 benchmark | — |

---

## Academic References

| Paper | Key Contribution to This Project |
|-------|----------------------------------|
| Briere, Oosterlinck & Szafarz (2015). *Virtual Currency, Tangible Return.* Journal of Asset Management. | BTC allocation cap of 1–5% (we use 10%); first evidence of BTC diversification benefit |
| Platanakis & Urquhart (2020). *Should Investors Include Bitcoin?* British Accounting Review. | Validates BTC benefit across 8 strategies out-of-sample; supports rolling window approach |
| Kajtazi & Moro (2019). *The Role of Bitcoin in Well Diversified Portfolios.* Int. Review of Financial Analysis. | Mean-CVaR framework; BTC improves returns more than it reduces risk |
| Ledoit & Wolf (2004). *Honey, I Shrunk the Sample Covariance Matrix.* Journal of Portfolio Management. | Shrinkage estimator reduces OOS estimation error — key improvement over raw sample covariance |
| Liu & Tsyvinski (2021). *Risks and Returns of Cryptocurrency.* Review of Financial Studies. | Crypto returns driven by crypto-specific factors, not traditional equity/bond factors |

All papers downloaded to `papers/`.

---

## Our Stance: How Much Bitcoin Should You Hold?

> **Recommended allocation: 5–10% for a moderate-risk investor.**

**Rationale**:
- BTC's high volatility (67% annualised) means even a 10% position materially increases portfolio risk
- The out-of-sample Sharpe improvement (0.90 → 1.33) justifies inclusion
- Ledoit-Wolf + BTC cap ≤ 10% is our **recommended strategy**: best risk-adjusted return without catastrophic drawdown
- The "BTC as diversifier" narrative is weaker post-2017 (Beta rose from -0.08 to +0.94), but return contribution remains compelling
- For more conservative clients (vol target < 10%): allocate 5–8%
- The case for BTC rests on **return enhancement**, not volatility reduction (consistent with Kajtazi & Moro 2019)

---

## Data Selection Rationale

| Choice | Pros | Cons |
|--------|------|------|
| **Use 2017–present** | Reflects mature BTC market; regulated exchanges; institutional participation | Short history (9 years); survivorship bias; exceptional bull run |
| Use 2014–present | More data points for optimization | Pre-2017 BTC was a different asset (low beta, retail-only) |
| Forward-looking assumptions | Not anchored to past anomalies | Highly subjective; no consensus on BTC risk premium |

**Our choice**: Calibrate on 3-year rolling windows starting from 2017, capturing the "modern" BTC market while maintaining out-of-sample discipline.

---

*Generated: 2026-04-20 | Tools: Python 3.8, yfinance, cvxpy, streamlit, sklearn*
