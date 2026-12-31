from pathlib import Path

import pandas as pd
import yfinance as yf

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def fetch_prices(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV prices, adjusted for splits and dividends."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No data returned for {ticker!r}")
    df.index.name = "date"
    return df


def load_prices(ticker: str, interval: str = "1d") -> pd.DataFrame:
    """Prices saved to data/raw/ by scripts/fetch_data.py."""
    return pd.read_csv(RAW_DIR / f"{ticker}_{interval}.csv", parse_dates=["date"], index_col="date")


def simple_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna().rename("return")
