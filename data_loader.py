"""
data_loader.py
Loads historical OHLCV stock data.

- If `yfinance` is installed and internet is available, pulls real data.
- Otherwise, falls back to a realistic synthetic OHLCV generator so the
  rest of the pipeline (indicators, signals, plotting) can be developed
  and tested offline.

Usage:
    from data_loader import load_price_data
    df = load_price_data("RELIANCE.NS", period="1y", interval="1d")
"""

import numpy as np
import pandas as pd


def _generate_synthetic_ohlcv(ticker: str, days: int = 250, seed: int = None) -> pd.DataFrame:
    """
    Generates realistic-looking daily OHLCV data using a geometric
    Brownian motion price path, so indicators behave sensibly
    (trends, pullbacks, volatility clustering).
    """
    if seed is None:
        seed = abs(hash(ticker)) % (2**32)
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)

    mu = 0.0004          # slight upward drift per day
    sigma = 0.016         # daily volatility
    start_price = 500 + (abs(hash(ticker)) % 1500)

    returns = rng.normal(mu, sigma, size=days)
    close = start_price * np.exp(np.cumsum(returns))

    daily_range = close * rng.uniform(0.005, 0.02, size=days)
    high = close + daily_range * rng.uniform(0.3, 1.0, size=days)
    low = close - daily_range * rng.uniform(0.3, 1.0, size=days)
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=days)
    volume = rng.integers(200_000, 5_000_000, size=days)

    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df.round(2)


def load_price_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Returns a DataFrame with columns: Open, High, Low, Close, Volume.

    Tries yfinance first; falls back to synthetic data (with a warning)
    if yfinance is unavailable or the download fails (e.g. no internet).
    """
    try:
        import yfinance as yf

        df = yf.download(ticker, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            raise ValueError("Empty dataframe returned by yfinance")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]]

    except Exception as exc:
        print(f"[data_loader] Could not fetch live data for '{ticker}' ({exc}).")
        print("[data_loader] Using synthetic OHLCV data instead so the pipeline still runs.")
        days_map = {"1y": 250, "6mo": 125, "3mo": 63, "2y": 500}
        days = days_map.get(period, 250)
        return _generate_synthetic_ohlcv(ticker, days=days)


if __name__ == "__main__":
    data = load_price_data("RELIANCE.NS", period="1y")
    print(data.head())
    print(f"\nLoaded {len(data)} rows for RELIANCE.NS")
