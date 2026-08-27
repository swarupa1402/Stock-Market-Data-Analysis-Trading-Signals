# Stock Market Data Analysis & Trading Signals

A Python project that analyzes historical stock market data, computes
technical indicators, and generates automated buy/sell trading signals
based on moving average crossovers filtered by RSI.

## Features
- **Data ingestion**: Pulls historical OHLCV data via `yfinance`, with an
  offline synthetic-data fallback so the project runs even without
  internet access or an API key.
- **Technical indicators** (implemented from scratch with pandas/NumPy):
  - Simple Moving Average (SMA 20 / SMA 50)
  - Exponential Moving Average (EMA)
  - Relative Strength Index (RSI, Wilder's smoothing)
  - MACD (MACD line, signal line, histogram)
- **Signal generation**: Golden Cross / Death Cross (SMA20 vs SMA50)
  filtered by RSI to reduce false signals in overbought/oversold zones.
- **Visualization**: Price chart with moving averages and buy/sell
  markers, plus RSI and MACD subplots.
- **Export**: Full indicator + signal dataset saved to CSV for further
  analysis in Excel/Power BI.

## Project Structure
```
stock-trading-signals/
├── data_loader.py     # Fetches OHLCV data (yfinance or synthetic fallback)
├── indicators.py      # SMA, EMA, RSI, MACD calculations
├── signals.py         # Buy/sell signal generation logic
├── main.py            # Pipeline: load -> indicators -> signals -> plot -> export
├── requirements.txt
└── outputs/           # Generated charts and CSVs (created on run)
```

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py --ticker RELIANCE.NS --period 1y
```

Arguments:
- `--ticker`: Any yfinance-compatible ticker (e.g. `RELIANCE.NS`, `TCS.NS`, `AAPL`)
- `--period`: History window — `6mo`, `1y`, `2y`, etc.

Output:
- `outputs/<TICKER>_chart.png` — price/MA/RSI/MACD chart with signal markers
- `outputs/<TICKER>_analysis.csv` — full indicator and signal dataset

## Sample Output
![Sample chart](outputs/RELIANCE_NS_chart.png)

## Notes
If `yfinance` cannot reach the internet (rate-limited, no connection, or
not installed), the pipeline automatically generates realistic synthetic
OHLCV data so indicator logic and signal generation can still be
demonstrated and tested end-to-end.

## Possible Extensions
- Backtest signal profitability (PnL, win rate, Sharpe ratio)
- Add more indicators (Bollinger Bands, ATR, Stochastic Oscillator)
- Support multi-ticker batch analysis
- Streamlit dashboard for interactive exploration
