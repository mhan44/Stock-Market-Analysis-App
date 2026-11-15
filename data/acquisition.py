"""
Description: Uses tickers.txt to download all one-minute bars from Alpaca Trading API. The download limit per request is 10,000 record, which is also called a page, so this script utilizes 
pagination to separate the acquisition into multiple page requests. 
"""
import time
from datetime import datetime, time as clock_time, timedelta, timezone
from getpass import getpass
from pathlib import Path
import pandas as pd
import requests

TICKERS = "./tickers.txt"
OUTPUT = Path("./alpaca_data")
START_YEAR = 2016
END_YEAR = 2026

key = input("Alpaca API Key: ").strip()
secret = getpass("Alpaca Secret Key: ").strip()

#1. Read ticker list
with open(TICKERS, "r", encoding="utf-8") as file:
    symbols = sorted({line.strip().upper() for line in file if line.strip()})

#Test
#symbols = ["AAPL"]

#2. Establish connection to Alpaca
session = requests.Session()
session.headers.update({
    "APCA-API-KEY-ID": key,
    "APCA-API-SECRET-KEY": secret,
})

"""
3. Define function which retrieves a page (10,000 records)
url = api endpoint
params = timeframe, start, end, limit, feed, adjustment, asof
"""

def get_page(url, params):
    #Attempt to extract page in 5 attempts
    for attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=60)

            #If too many requests/limited rate exceeded, get time until the current request resets its rate limit
            if response.status_code == 429:
                reset = float(response.headers.get("X-RateLimit-Reset")) 
                
                #Wait x seconds until Alpaca resets the rate limit by subtracting the current timestamp from the reset timestamp
                try:
                    wait = max(1, reset - time.time() + 1) 
                except (TypeError, ValueError):
                    wait = 60 #If no reset timestamp, just wait 60s

                print(f"Rate limited; retrying in {wait:.1f} seconds...")
                time.sleep(wait)

            #Retry server errors
            if response.status_code in (500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue

            #If authentication/permission errors, terminate
            if response.status_code in (401, 403):
                raise SystemExit(f"Alpaca access error: {response.status_code}")

            response.raise_for_status()
            return response.json() #return page

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt == 4:
                raise #if last attempt, pass this exception to caller
            time.sleep(2 ** attempt) #Exponential backoff 

    raise RuntimeError("Alpaca failed after 5 attempts")


"""
4. Define function which utilizes get_page() to extract all records of a symbol from a year 
"""
def download_year(symbol, year):
    start = datetime(year, 1, 1, tzinfo=timezone.utc) #timezone aware start datetime: 20xx-01-01 00:00:00+00:00
    #End datetime, takes the earliest of 2 values: 
    #1. The succeeding year of the start year minus one minute = last minute of the start year. 
    #2. The most recent 15 minutes of the current start year (the year now), to prevent requesting future data   
    end = min(
        datetime(year + 1, 1, 1, tzinfo=timezone.utc) - timedelta(minutes=1),
        datetime.now(timezone.utc) - timedelta(minutes=20),
    )
    #Validity check
    if start >= end:
        return []

    #Alpaca API endpoint
    url = f"https://data.alpaca.markets/v2/stocks/{symbol}/bars"
    params = {
        "timeframe": "1Min", #Retrieve 1 minute OHLCV bars
        "start": start.isoformat(), #Start of requested period
        "end": end.isoformat(), #End of requested period
        "limit": 10000, #10000 bars per page
        "feed": "sip", #SIP consolidated U.S. market data
        "adjustment": "split", #Adjust for split shares, where companies split shares by a ratio that amounts to equal equity for shareholders but lower price per share
        "asof": "-",  #Do not map older ticker names onto newer ones
    }

    bars = []
    #Pagination loop
    while True:
        payload = get_page(url, params) #Request a page and store in a dictionary
        bars.extend(payload["bars"] or []) #Retrieve bars and extend each bar to bars
        token = payload.get("next_page_token") #Retrieve token from Alpaca that denotes if there is more data to be retrieve, if none, stop
        if not token:
            break
        params["page_token"] = token
    return bars #return all symbol bars for the year

"""
5. Main loop
"""
#Calculate current size of dataset
stored_bytes = sum(p.stat().st_size for p in OUTPUT.rglob("*.parquet"))
print(f"Starting {len(symbols)} symbols; existing data: {stored_bytes / (1000**3):.2f} GB")

for i, symbol in enumerate(symbols, start=1):
    for year in range(START_YEAR, END_YEAR + 1):
        path = OUTPUT / f"symbol={symbol}" / f"year={year}" / "bars.parquet"
        if path.exists():
            continue  #Do not redownload finished files

        try:
            bars = download_year(symbol, year)
            if not bars: #If empty, skip
                print(f"[{i}/{len(symbols)}] {symbol} {year}: no data")
                continue

            #Define columns
            df = pd.DataFrame(bars).rename(columns={
                "t": "timestamp", "o": "open", "h": "high", "l": "low",
                "c": "close", "v": "volume", "n": "trade_count", "vw": "vwap",
            })
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True) #Convert timestamp

            #Keep regular trading hours: 09:30–16:00 America/New_York
            eastern = df["timestamp"].dt.tz_convert("America/New_York").dt.time
            df = df[(eastern >= clock_time(9, 30)) & (eastern < clock_time(16, 0))]
            if df.empty:
                print(f"[{i}/{len(symbols)}] {symbol} {year}: no regular-session bars")
                continue

            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp") #Drop duplicates
            df["source"] = "alpaca_sip" #Source
            df["adjustment"] = "split" #Adjustment type

            path.parent.mkdir(parents=True, exist_ok=True) #If exist, dont create, validate path

            #Save downloaded records to Parquet
            df.to_parquet(path, index=False, compression="zstd")

            #Update total downloaded size
            file_size = path.stat().st_size
            stored_bytes += file_size

            print(
                f"[{i}/{len(symbols)}] {symbol} {year}: "
                f"{len(df):,} bars | "
                f"{stored_bytes / (1000**3):.2f} GB"
            )

        except Exception as e:
            print(f"Error downloading {symbol} {year}: {e}")
            continue