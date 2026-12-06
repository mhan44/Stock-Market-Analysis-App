"""
Phase 3.5: Feature engineering and preparation for model training

Input: hdfs://localhost:9000/stocks/processed/daily
Output: hdfs://localhost:9000/stocks/processed/features

The resulting Parquet dataset is partitioned into training, validation, and testing sets.
"""

from pyspark.sql import SparkSession, Window, functions as F

HDFS_DAILY = "hdfs://localhost:9000/stocks/processed/daily"
HDFS_FEATURES = "hdfs://localhost:9000/stocks/processed/features"

spark = (
    SparkSession.builder
    .appName("stock_feature_engineering")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "128")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

#1. Read data
daily = spark.read.parquet(HDFS_DAILY)
#daily = daily.filter(F.col("symbol").isin("AAPL", "MSFT"))

#Partition by symbol (grouping) and ordered chronologically.
chronological = Window.partitionBy("symbol").orderBy("trade_date")
last_5 = chronological.rowsBetween(-4, 0) #current and prior 4 sessions
last_20 = chronological.rowsBetween(-19, 0) #current and prior 19 sessions
prev_20 = chronological.rowsBetween(-20, -1) #excluding current, prior 20 sessions

#2. Features - Moving averages, SD, volume ratio, validation counters
features = (
    daily
    .withColumn("previous_close", F.lag("close", 1).over(chronological)) #previous row (day) closing price
    .withColumn("return_1d_percent", 100.0 * (F.col("close") / F.col("previous_close") - 1.0)) #percentage return after 1 day
    .withColumn("mov_avg_5", F.avg("close").over(last_5)) #average closing price over past 5 days
    .withColumn("mov_avg_20", F.avg("close").over(last_20)) #average closing price over past 20 days
    .withColumn("n_mov_avg_5", F.count("close").over(last_5)) #number of valid closing prices in the past 5 days
    .withColumn("n_mov_avg_20", F.count("close").over(last_20)) #number of valid closing prices in the past 20 days
    .withColumn("close_vs_mov_avg_5_percent", 100.0 * (F.col("close") / F.col("mov_avg_5") - 1.0)) #% difference in current closing price vs 5-day moving average
    .withColumn("close_vs_mov_avg_20_percent", 100.0 * (F.col("close") / F.col("mov_avg_20") - 1.0)) #% difference in current closing price vs 20-day moving average
    .withColumn("SD_20d_percent", F.stddev_samp("return_1d_percent").over(last_20)) #standard deviation in the percentage return in the past 20 days
    .withColumn("validate_20d", F.count("return_1d_percent").over(last_20)) #number of valid previous sessions, ensures SD_20d_percent 
    .withColumn("avg_volume_prev20", F.avg("volume").over(prev_20)) #average volume (# of trades / shares moved) of the previus 20 sessions 
    .withColumn("n_volume_prev20", F.count("volume").over(prev_20)) #number of valid previous volume entries
    .withColumn("volume_ratio_20d", F.when(F.col("avg_volume_prev20") > 0, F.col("volume") / F.col("avg_volume_prev20"))) #ratio of the current volume vs average of the previos 20 sessions
    .withColumn("intraday_range_percent", 100.0 * (F.col("high") - F.col("low")) / F.col("open")) #percentage price range in the current day
)

#3. Labels: closing price in 5 future sessions
features = (
    features
    .withColumn("future_5d_close", F.lead("close", 5).over(chronological))
    .withColumn("future_trade_5d_date", F.lead("trade_date", 5).over(chronological))
    .withColumn("return_5d_percent", 100.0 * (F.col("future_5d_close") / F.col("close") - 1.0))
    .withColumn("direction_5d", F.when(F.col("return_5d_percent") > 0, F.lit(1.0)).otherwise(F.lit(0.0))) #positive return = 1.0 = rising, else falling
)

#4. Split chronologically for modeling - The future trade date must remain in the same split as the input date, preventing train/validation/test target leakage.
def time_split(date_column):
    return (
        F.when(date_column < F.to_date(F.lit("2023-01-01")), F.lit("train"))
        .when(date_column < F.to_date(F.lit("2025-01-01")), F.lit("validation"))
        .otherwise(F.lit("test"))
    )

features = (
    features
    .withColumn("split", time_split(F.col("trade_date")))
    .withColumn("future_split", time_split(F.col("future_trade_5d_date")))
    .filter(
        (F.col("n_mov_avg_5") == 5)
        & (F.col("n_mov_avg_20") == 20)
        & (F.col("validate_20d") == 20)
        & (F.col("n_volume_prev20") == 20)
        & (F.col("avg_volume_prev20") > 0)
        & F.col("future_5d_close").isNotNull()
        & (F.col("split") == F.col("future_split"))
    )
    .select(
        "symbol", "trade_date", "close", "volume", "trade_count", "minute_bars", "return_1d_percent", "mov_avg_5", "mov_avg_20",
        "close_vs_mov_avg_5_percent", "close_vs_mov_avg_20_percent", "SD_20d_percent", "volume_ratio_20d", "intraday_range_percent",
        "return_5d_percent", "direction_5d", "split"
    )
)

#5. Write and create split=train, split=validation, split=test
output_path = HDFS_FEATURES
features.write.mode("overwrite").partitionBy("split").parquet(output_path)
print(f"Saved ML-ready features to {output_path}")

"""
#6. Test
df = spark.read.parquet(
    "hdfs://localhost:9000/stocks/processed/features"
)

df.groupBy("split").count().show()

df.select(
    "symbol",
    "trade_date",
    "return_1d_percent",
    "mov_avg_5",
    "mov_avg_20",
    "return_5d_percent",
    "direction_5d"
).show(10, truncate=False)
"""

spark.stop()