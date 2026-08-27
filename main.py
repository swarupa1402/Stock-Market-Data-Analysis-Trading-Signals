"""
main.py
Stock Market Data Analysis & Trading Signals

Pipeline:
    1. Load historical OHLCV data (yfinance, with synthetic fallback)
    2. Compute technical indicators (SMA, EMA, RSI, MACD)
    3. Generate buy/sell signals from SMA20/SMA50 crossover + RSI filter
    4. Visualize price, moving averages, RSI, MACD, and signal markers
    5. Export results to CSV

Run:
    python main.py --ticker RELIANCE.NS --period 1y
"""

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from data_loader import load_price_data
from indicators import add_all_indicators
from signals import generate_ma_crossover_signals, summarize_signals


def run(ticker: str, period: str, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading data for {ticker} ({period})...")
    df = load_price_data(ticker, period=period)

    print("Calculating technical indicators (SMA, EMA, RSI, MACD)...")
    df = add_all_indicators(df)

    print("Generating buy/sell signals...")
    df = generate_ma_crossover_signals(df)

    summary = summarize_signals(df)
    print(f"\nBUY signals ({summary['num_buy_signals']}): {summary['buy_dates']}")
    print(f"SELL signals ({summary['num_sell_signals']}): {summary['sell_dates']}")

    csv_path = os.path.join(output_dir, f"{ticker.replace('.', '_')}_analysis.csv")
    df.to_csv(csv_path)
    print(f"\nSaved full indicator/signal data to {csv_path}")

    chart_path = os.path.join(output_dir, f"{ticker.replace('.', '_')}_chart.png")
    plot_analysis(df, ticker, chart_path)
    print(f"Saved chart to {chart_path}")

    return df


def plot_analysis(df, ticker: str, save_path: str):
    fig, axes = plt.subplots(
        3, 1, figsize=(13, 10), sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1]},
    )

    # --- Price + Moving Averages + Buy/Sell markers ---
    ax = axes[0]
    ax.plot(df.index, df["Close"], label="Close", color="#1f3864", linewidth=1.3)
    ax.plot(df.index, df["SMA20"], label="SMA 20", color="#e67e22", linewidth=1)
    ax.plot(df.index, df["SMA50"], label="SMA 50", color="#8e44ad", linewidth=1)

    buys = df[df["Signal"] == 1]
    sells = df[df["Signal"] == -1]
    ax.scatter(buys.index, buys["Close"], marker="^", color="green", s=100, label="BUY", zorder=5)
    ax.scatter(sells.index, sells["Close"], marker="v", color="red", s=100, label="SELL", zorder=5)

    ax.set_title(f"{ticker} — Price, Moving Averages & Trading Signals")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    # --- RSI ---
    ax = axes[1]
    ax.plot(df.index, df["RSI14"], color="#2980b9", linewidth=1)
    ax.axhline(70, color="red", linestyle="--", linewidth=0.8)
    ax.axhline(30, color="green", linestyle="--", linewidth=0.8)
    ax.set_ylabel("RSI (14)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)

    # --- MACD ---
    ax = axes[2]
    ax.plot(df.index, df["MACD"], label="MACD", color="#16a085", linewidth=1)
    ax.plot(df.index, df["MACD_Signal"], label="Signal Line", color="#e67e22", linewidth=1)
    bar_colors = (df["Histogram"] > 0).map({True: "#27ae60", False: "#c0392b"})
    ax.bar(df.index, df["Histogram"], color=bar_colors, width=1.0, alpha=0.6)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylabel("MACD")
    ax.grid(alpha=0.3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Market Data Analysis & Trading Signals")
    parser.add_argument("--ticker", type=str, default="RELIANCE.NS", help="Ticker symbol (yfinance format)")
    parser.add_argument("--period", type=str, default="1y", help="History period, e.g. 6mo, 1y, 2y")
    args = parser.parse_args()

    run(args.ticker, args.period)
