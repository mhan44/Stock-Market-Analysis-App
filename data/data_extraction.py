"""Download Alpaca historical SIP one-minute stock bars to partitioned Parquet.

Run with Python 3.10+ on Windows. This tool is data-only and never places trades.

Requirements: pip install requests pandas pyarrow
Environment: ALPACA_API_KEY and ALPACA_API_SECRET
Tickers: E:/DATA603/tickers.txt, one symbol per line
Output: E:/DATA603/alpaca_data/sip_1min/symbol=AAPL/year=2016/bars.parquet

Start with: python download_alpaca_603.py --pilot --output E:/DATA603/alpaca_data/sip_1min
Then run:   python download_alpaca_603.py --output E:/DATA603/alpaca_data/sip_1min
"""

import argparse
import os
import time
from datetime import datetime, time as clock_time, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

API_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
SCHEMA = pa.schema([
    ("timestamp", pa.timestamp("ns", tz="UTC")),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.int64()),
    ("trade_count", pa.int64()),
    ("vwap", pa.float64()),
])


def fetch_page(session, symbol, params, delay):
    """Retry 429/server errors; throttle overall request count."""
    for attempt in range(6):
        response = None
        try:
            response = session.get(API_URL.format(symbol=symbol), params=params, timeout=90)
            if response.status_code == 429:
                pause = max(float(response.headers.get("Retry-After", 60)), 5)
                print(f"    Rate limited; sleeping {pause:.0f} seconds", flush=True)
                time.sleep(pause)
                continue
            if response.status_code >= 500:
                raise requests.HTTPError(f"Server returned {response.status_code}")
            response.raise_for_status()  # 401/403 are fatal: fix keys/permissions
            result = response.json()
            time.sleep(delay)  # free tier is roughly 200 requests per minute
            return result
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            if isinstance(exc, requests.HTTPError) and response is not None and response.status_code in (401, 403):
                raise
            if attempt == 5:
                raise RuntimeError(f"Alpaca request failed for {symbol}: {exc}") from exc
            time.sleep(min(2 ** attempt * 2, 60))
    raise RuntimeError(f"Too many retries for {symbol}")


def normalize_bars(bars, regular_hours_only=True):
    """Keep only US normal-session 9:30–16:00 ET bars by default."""
    df = pd.DataFrame.from_records(bars)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["t"], utc=True)
    if regular_hours_only:
        ny = df["timestamp"].dt.tz_convert("America/New_York")
        times = ny.dt.time
        df = df.loc[(times >= clock_time(9, 30)) & (times < clock_time(16, 0))].copy()
    if df.empty:
        return df
    renamed = {"o": "open", "h": "high", "l": "low", "c": "close",
               "v": "volume", "n": "trade_count", "vw": "vwap"}
    df = df.rename(columns=renamed)
    for col in ("open", "high", "low", "close", "vwap"):
        if col not in df:
            df[col] = None
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in ("volume", "trade_count"):
        if col not in df:
            df[col] = None
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df[SCHEMA.names]


def download_year(session, symbol, year, output_root, cutoff, delay, regular_hours_only):
    dest_dir = output_root / f"symbol={symbol}" / f"year={year}"
    dest = dest_dir / "bars.parquet"
    empty_marker = dest_dir / "_NO_DATA"
    if dest.exists() or empty_marker.exists():
        return "skipped", 0, 0
