"""
Export the most recent year of closing prices from HDFS to CSV
"""

import csv
from pathlib import Path
from datetime import timedelta
from pyspark.sql import SparkSession, functions as F

HDFS_DAILY = "hdfs://localhost:9000/stocks/processed/daily"

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "frontend"
    / "data"
    / "stock_history.csv"
)

spark = (
    SparkSession.builder
    .appName("export_stock_history")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

#1. Read data
daily = spark.read.parquet(HDFS_DAILY)

#2. Get latest date
latest_date = daily.agg(F.max("trade_date").alias("latest")).first()["latest"]

cutoff_date = latest_date - timedelta(days=365)

#3. Select recent historical prices
history = (
    daily
    .filter(F.col("trade_date") >= F.lit(cutoff_date))
    .select("symbol", "trade_date", "close")
)

#4. Export to csv
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

row_count = 0

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["symbol", "trade_date", "close"])

    for row in history.toLocalIterator():
        writer.writerow([
            row["symbol"],
            row["trade_date"],
            row["close"]
        ])
        row_count += 1

print(f"Exported {row_count:,} historical records.")
print(f"Date range: {cutoff_date} to {latest_date}")
print(f"Saved to: {OUTPUT}")

spark.stop()