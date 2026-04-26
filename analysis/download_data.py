"""
Phase 1: Download and preprocess price data for all assets.
Saves prices.csv and returns.csv to the data/ directory.
"""

import yfinance as yf
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

TICKERS = {
    "SPY": "US Large Cap Equity",
    "GLD": "Gold",
    "TLT": "US Long-Term Treasury",
    "VEU": "International Equity (ex-US)",
    "BTC-USD": "Bitcoin",
    "QAI": "Hedge Fund Replication ETF",
}

START_DATE = "2010-01-01"
# BTC trades 365 days/year; equities trade ~252 days/year
TRADING_DAYS = {"BTC-USD": 365, "default": 252}


def download_prices(tickers: dict, start: str) -> pd.DataFrame:
    print(f"Downloading data from {start} to today...")
    raw = yf.download(
        list(tickers.keys()),
        start=start,
        auto_adjust=True,
        progress=True,
    )["Close"]
    raw.columns.name = None
    return raw


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    # Forward-fill missing values (weekends/holidays for BTC already filled by Yahoo)
    prices = prices.ffill()
    # Drop any leading rows where all equity data is NaN (BTC starts later)
    prices = prices.dropna(how="all")
    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def print_summary(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    print("\n=== Data Summary ===")
    print(f"Date range : {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"Total rows : {len(prices)}\n")
    print("Per-asset coverage:")
    for col in prices.columns:
        valid = prices[col].dropna()
        missing = prices[col].isna().sum()
        print(f"  {col:<10} start={valid.index[0].date()}  rows={len(valid)}  missing={missing}")


def main():
    prices = download_prices(TICKERS, START_DATE)
    prices = clean_prices(prices)
    returns = compute_returns(prices)

    prices.to_csv(DATA_DIR / "prices.csv")
    returns.to_csv(DATA_DIR / "returns.csv")

    print_summary(prices, returns)
    print(f"\nSaved → {DATA_DIR / 'prices.csv'}")
    print(f"Saved → {DATA_DIR / 'returns.csv'}")


if __name__ == "__main__":
    main()
