"""
signals.py
Generates buy/sell trading signals from technical indicators using
two rules, combined:

  1. Moving Average Crossover: SMA20 crosses above/below SMA50
       -> Golden Cross (bullish) / Death Cross (bearish)
  2. RSI filter: avoids buying when RSI > 70 (overbought) and
       avoids selling when RSI < 30 (oversold), to reduce false signals.

Output: a 'Signal' column with values 1 (BUY), -1 (SELL), 0 (HOLD).
"""

import numpy as np
import pandas as pd


def generate_ma_crossover_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects df to already have SMA20, SMA50, RSI14 columns
    (see indicators.add_all_indicators).
    Returns a new DataFrame with a 'Signal' and 'Position' column.
    """
    out = df.copy()

    prev_diff = (out["SMA20"] - out["SMA50"]).shift(1)
    curr_diff = out["SMA20"] - out["SMA50"]

    golden_cross = (prev_diff <= 0) & (curr_diff > 0)   # SMA20 crosses above SMA50
    death_cross = (prev_diff >= 0) & (curr_diff < 0)    # SMA20 crosses below SMA50

    signal = pd.Series(0, index=out.index)
    signal[golden_cross & (out["RSI14"] < 70)] = 1
    signal[death_cross & (out["RSI14"] > 30)] = -1

    out["Signal"] = signal

    # Position: +1 while holding long after a BUY, 0 otherwise (flips on SELL)
    position = out["Signal"].replace(0, np.nan).ffill().fillna(0)
    position = position.clip(lower=0)  # long-only strategy
    out["Position"] = position

    return out


def summarize_signals(df: pd.DataFrame) -> dict:
    """Quick summary stats: number of buy/sell signals and dates."""
    buys = df[df["Signal"] == 1]
    sells = df[df["Signal"] == -1]
    return {
        "num_buy_signals": len(buys),
        "num_sell_signals": len(sells),
        "buy_dates": list(buys.index.strftime("%Y-%m-%d")),
        "sell_dates": list(sells.index.strftime("%Y-%m-%d")),
    }
