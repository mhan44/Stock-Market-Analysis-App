"""
Description: Phase 3 PySpark ETL and data integration for split-adjusted OHLCV bars, as well as data partitioning for model training
"""
from pyspark.sql import SparkSession, functions as F

HDFS_INPUT = 'hdfs://localhost:9000/stocks/raw/alpaca_data'
HDFS_OUTPUT = 'hdfs://localhost:9000/stocks/processed'

#1. Initialize SparkSession
spark = (
    SparkSession.builder
    .appName('stock_data_integration')
    .config('spark.sql.session.timeZone', 'UTC') #match alpaca timezone
    .config('spark.sql.shuffle.partitions', '128')
    .config('spark.sql.adaptive.enabled', 'true')
    .config('spark.hadoop.dfs.replication', '1')
    .config('spark.sql.legacy.parquet.nanosAsLong', 'true') #compatibiltiy with parquet timestamps (nano vs microsecond)
    .getOrCreate()
)
spark.sparkContext.setLogLevel('WARN') #print general information, warnings, and errors

#2. Load HDFS dataset
df = spark.read.parquet(HDFS_INPUT)

"""
#Test multiple stock-year partitions
TEST_SYMBOLS = ["AAPL", "MSFT"]
TEST_YEARS = [2016, 2017]

paths = [
    f"{HDFS_INPUT}/symbol={symbol}/year={year}"
    for symbol in TEST_SYMBOLS
    for year in TEST_YEARS
]

df = (
    spark.read
    .option("basePath", HDFS_INPUT)
    .parquet(*paths)
)
"""

#df = (spark.read.option("basePath", HDFS_INPUT).parquet(f"{HDFS_INPUT}/symbol=AAPL/year=2016"))
#df.printSchema() #print schema
#df.show(5, truncate=False) #print 5 records 

#Convert nanosecond timestamps to microsecond timestamps
df = df.withColumn("timestamp", F.expr("timestamp_micros(timestamp DIV 1000)"))
#df.printSchema()
#df.show(5, truncate=False)

#3. Validation, cleaning
important_features = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count"]

#Count null values
#df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in important_features]).show()

#Count duplicate timestamp bars
#duplicates = (df.groupBy("symbol", "timestamp").count().filter(F.col("count") > 1))
#print("Duplicate timestamp groups:", duplicates.count())

#Drop null values for important features
df_clean = df.dropna(subset=important_features)

#Remove nulls from prices
for c in ["open", "high", "low", "close"]: df_clean = df_clean.filter(~F.isnan(F.col(c)))

#Remove records with invalid/inconsistent price values; no negative prices or volume, high must be the max, low must be min
df_clean = df_clean.filter(
    (F.col("open") > 0) &
    (F.col("high") > 0) &
    (F.col("low") > 0) &
    (F.col("close") > 0) &
    (F.col("volume") >= 0) &
    (F.col("high") >= F.greatest("open", "low", "close")) &
    (F.col("trade_count") >= 0) &
    (F.col("low") <= F.least("open", "high", "close"))
)

#Drop duplicate records of minute bars
df_clean = df_clean.dropDuplicates(["symbol", "timestamp"])

#Compare record counts
#original_count = df.count()
#clean_count = df_clean.count()

#print(f"Original records: {original_count:,}")
#print(f"Cleaned records: {clean_count:,}")
#print(f"Removed records: {original_count - clean_count:,}")

#Display cleaned records
#df_clean.show(5, truncate=False)

#4. Aggregate records into daily form

#Convert UTC timestamps to EST and extract trading date
df_daily = df_clean.withColumn("trade_date", F.to_date(F.from_utc_timestamp("timestamp", "America/New_York")))

#Aggregate minute records into daily, taking max/min values
df_daily = df_daily.groupBy("symbol", "trade_date").agg(
    F.min_by("open", "timestamp").alias("open"),
    F.max("high").alias("high"),
    F.min("low").alias("low"),
    F.max_by("close", "timestamp").alias("close"),
    F.sum("volume").alias("volume"),
    F.sum("trade_count").alias("trade_count"),
    F.count("*").alias("minute_bars")
)

#Display daily data
#df_daily.show(10, truncate=False)
#print("Total daily observations:", df_daily.count())

#5. Test

#Check result schema
#df_daily.printSchema()

#Display the first 10 days
#df_daily.orderBy("trade_date").show(10, truncate=False)

#print("Minute records:", df_clean.count())
#print("Daily records:", df_daily.count())

#Verify daily OHLC price consistency
#invalid_days = df_daily.filter(
#    (F.col("high") < F.greatest("open", "close", "low")) |
#    (F.col("low") > F.least("open", "close"))
#)
#print("Invalid daily observations:", invalid_days.count())

#6. Save results
df_daily.write.mode("overwrite").parquet(f"{HDFS_OUTPUT}/daily")
print(f"Processed dataset saved to: {HDFS_OUTPUT}/daily")

#7. Verify saved results
#df_saved = spark.read.parquet(f"{HDFS_OUTPUT}/daily")

#df_saved.printSchema()
#df_saved.show(5, truncate=False)

#print("Saved daily observations:", df_saved.count())

#Verify daily record counts for each stock and year
#df_saved.groupBy("symbol", F.year("trade_date").alias("year")).count().orderBy("symbol", "year").show()

spark.stop()