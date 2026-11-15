"""
Description: Generates a list of 1000 random tickers from the Alpaca Trading API that don't already exist in the combined sp500 list. 
Combines both sets to produce a final set of unique symbols.  
"""
import requests
import random
import re
from getpass import getpass

#9. Randomly select 800 tickers from Alpaca not in the merged list
key = input("Enter Alpaca API Key: ").strip() 
secret = getpass("Enter Alpaca Secret Key: ").strip()
url = "https://paper-api.alpaca.markets/v2/assets" #requires key

try:
    response = requests.get(
        url,
        headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
        params={"status": "active", "asset_class": "us_equity"},
        timeout=60
    )
    response.raise_for_status() #On HTTP error, raise exception, terminate script if error
    assets = response.json()
    print(f"Retrieved {len(assets)} assets.")
except requests.exceptions.Timeout:
    raise SystemExit(f"Error: Alpaca API timed out.")
except requests.exceptions.HTTPError as e:
    raise SystemExit(f"Error: Alpaca API returned {e.response.status_code}")
except requests.exceptions.ConnectionError:
    raise SystemExit(f"Error: Could not connect to Alpaca.")
except requests.exceptions.RequestException as e:
    raise SystemExit(f"Error: Request failed: {e}")

#Create regex object that filters non-stock terms such as ETFs, ETNs, and trust funds. We want only stocks
exclude = re.compile(r"\b(ETF|ETN|TRUST|FUND|WARRANTS?|RIGHTS?|PREFERRED|DEPOSITARY|UNITS?|BONDS?|DEBENTURES?|NOTES?)\b", re.IGNORECASE)

#Read sp500_merged
with open("./sp500_merged.txt", "r", encoding="utf-8") as file:
    existing_symbols = {line.strip() for line in file if line.strip()}
    current_size = len(existing_symbols)
    print(f"Existing dataset size: {current_size}")

#11. Filter stocks from the top 4 U.S. stock exchanges: Nasdaq, NYSE, AMEX, BATS
candidates = []
for asset in assets:
    symbol = asset["symbol"]
    if(
        asset["tradable"] == True
        and asset["exchange"] in {"NASDAQ", "NYSE", "AMEX", "BATS"}
        and not exclude.search(asset["name"])
        and symbol not in existing_symbols
    ):
        candidates.append(symbol)
print(f"Eligible candidate symbols: {len(candidates)}")

#12. Randomly select 1000 symbols from eligible candidates and combine with existing set
symbols = random.Random(1).sample(candidates, 1000)
final_symbols = sorted(existing_symbols | set(symbols)) #convert to set for unique elements
print(f"Final # of symbols: {len(final_symbols)}")

#13. Write final list of symbols to text file
with open("./tickers.txt", "w", encoding="utf-8") as file:
    for symbol in final_symbols:
        file.write(f"{symbol}\n")

print(f"Wrote {len(final_symbols)} symbols to tickers.txt")