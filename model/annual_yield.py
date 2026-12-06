"""
Phase 4.5: Script which calculates historical annual yield percentage, to be used in frontend

Input:  /stocks/processed/daily
Output: /stocks/processed/annual_returns
"""

import csv
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F

HDFS_DAILY = "hdfs://localhost:9000/stocks/processed/daily"
HDFS_OUTPUT = "hdfs://localhost:9000/stocks/processed/annual_returns"

spark = (
    SparkSession.builder
    .appName("stock_annual_returns")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

#1. Read data
daily = spark.read.parquet(HDFS_DAILY)

#2. Chronological window per stock
chronological = (Window.partitionBy("symbol").orderBy("trade_date"))
latest_first = (Window.partitionBy("symbol").orderBy(F.col("trade_date").desc()))
latest_date = daily.agg(F.max("trade_date")).first()[0]

#3. Calculate historical one-year price returns
annual = (
    daily
    .withColumn("previous_1y_close", F.lag("close", 252).over(chronological))
    .withColumn("previous_1y_date", F.lag("trade_date", 252).over(chronological))
    .withColumn("days_between", F.datediff("trade_date", "previous_1y_date"))
    .withColumn("latest_rank", F.row_number().over(latest_first))
    .filter(
        (F.col("latest_rank") == 1)
        & (F.col("previous_1y_close") > 0)
        & (F.col("days_between").between(340, 390))
        & (F.col("trade_date") >= F.date_sub(F.lit(latest_date), 7))
    )
    .withColumn(
        "annual_return_percent",
        100.0 * (F.col("close") / F.col("previous_1y_close") - 1.0)
    )
    .select(
        "symbol",
        "trade_date",
        "close",
        "previous_1y_close",
        "previous_1y_date",
        "days_between",
        "annual_return_percent"
    )
)

#4. Display best five stocks
print("Top 5 best-performing stocks:")
annual.orderBy(F.desc("annual_return_percent")).show(5, truncate=False)

#5. Display worst five stocks
print("Top 5 worst-performing stocks:")
annual.orderBy(F.asc("annual_return_percent")).show(5, truncate=False)

#6. Save results in HDFS
annual.write.mode("overwrite").parquet(HDFS_OUTPUT)

#7. Save results to CSV
OUTPUT_CSV = (Path(__file__).resolve().parent.parent
    / "frontend"
    / "data"
    / "annual_returns.csv"
)

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

columns = [
    "symbol",
    "trade_date",
    "close",
    "previous_1y_close",
    "previous_1y_date",
    "days_between",
    "annual_return_percent"
]

with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(
        row.asDict() for row in annual.collect()
    )

print(f"Saved annual returns to {HDFS_OUTPUT}")
print(f"Saved frontend CSV to {OUTPUT_CSV}")

spark.stop()