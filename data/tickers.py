"""
Description: Generates ~700 ticker symbols from the S&P of 2016 and 2026 from a forked pyQ project and Wikipedia, respectively. 
Creates a text file of the combined smybols to use for data extraction
""" 
import pandas as pd
from pathlib import Path

#Define function that standardizes ticker naming formats across the wikipedia and 2016 repository
def clean_symbols(df):
    df = df.copy()
    #replaces '-' in the 2016 version with '.' that the wikipedia source uses
    df["Symbol"] = (df["Symbol"].str.strip().str.upper().str.replace("-", ".", regex=False))
    df = df.dropna(subset=["Symbol"]) 
    df = df[df["Symbol"] != "SPY"]

    return df.drop_duplicates(subset=["Symbol"])

headers = {"User-Agent": "DATA603 Educational Assignment"}

#1. Retrieve the current S&P500 list from wikipedia, date: 11/10/2026
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
df = pd.read_html(url, storage_options=headers)[0]
sp500 = df[["Symbol"]].copy()
print(f"Total symbols: {len(sp500)}")
print(sp500[:10])

#2. Retrieve 2016 S&P 500 list from github repository, a forked version of pyQ by Rimon Barr, list last updated Jul 31, 2016
url_2016 = "https://raw.githubusercontent.com/ByteJuggler/pyq/master/sp500_tickers.txt"
sp500_2016 = pd.read_csv(url_2016, header=None, names=["Symbol"])

#3. Clean strings
sp500 = clean_symbols(sp500)
sp500_2016 = clean_symbols(sp500_2016)

#4. Source each ticker
sp500["in_current"] = True
sp500_2016["in_2016"] = True

#5. Outer join dataframes to retain ticker symbols from either source
combined = pd.merge(sp500, sp500_2016, on="Symbol", how="outer")
                    
#6. Fill missing membership indicators and combine sets
combined[["in_2016", "in_current"]] = (combined[["in_2016", "in_current"]].fillna(False).astype(bool))
combined = combined.sort_values("Symbol").reset_index(drop=True)
symbols = combined["Symbol"].tolist()

#7. Write to .txt file the final ticker symbol list of exclusive stocks from 2016 and 2026
output = Path("./sp500_merged.txt")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(symbols) + "\n", encoding="utf-8")
combined.to_csv("./sp500_merged.csv", index=False) #Reference dataset including source information (2016, 2026, or both)

#8. Final merged SP500 summary
print("================================================================")
print(f"2016 symbols: {len(sp500_2016)}")
print(f"Current symbols: {len(sp500)}")
print(f"Combined unique symbols: {len(symbols)}")
print(f"Saved {len(symbols)} symbols to {output.resolve()}")
print("================================================================")