"""
indicators.py
Implements common technical indicators from scratch using pandas/numpy:
    - Simple Moving Average (SMA)
    - Exponential Moving Average (EMA)
    - Relative Strength Index (RSI)
    - MACD (Moving Average Convergence Divergence)
"""

import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """
    Relative Strength Index (Wilder's smoothing method).
    Returns values between 0 and 100.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi_values = 100 - (100 / (1 + rs))
    rsi_values[avg_loss == 0] = 100
    rsi_values[(avg_gain == 0) & (avg_loss == 0)] = 50
    return rsi_values


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    MACD line, signal line, and histogram.
    Returns a DataFrame with columns: MACD, Signal, Histogram.
    """
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame({"MACD": macd_line, "MACD_Signal": signal_line, "Histogram": histogram})


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds SMA20, SMA50, EMA20, RSI14, and MACD columns to a price DataFrame
    that has a 'Close' column. Returns a new DataFrame (does not mutate input).
    """
    out = df.copy()
    out["SMA20"] = sma(out["Close"], 20)
    out["SMA50"] = sma(out["Close"], 50)
    out["EMA20"] = ema(out["Close"], 20)
    out["RSI14"] = rsi(out["Close"], 14)

    macd_df = macd(out["Close"])
    out = out.join(macd_df)
    return out
