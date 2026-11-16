"""
Description: Phase 3 PySpark ETL and data integration for split-adjusted OHLCV bars, as well as data partitioning for model training
"""
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.sql.types import IntegralType

HDFS_INPUT = 'hdfs://localhost:9000/stocks/raw/alpaca_data'
HDFS_OUTPUT = 'hdfs://localhost:9000/stocks/processed'

#1. Initialize SparkSession
spark = (
    SparkSession.builder
    .appName('stock_data_integration')
    .config('spark.sql.session.timeZone', 'UTC') #match alpaca timezone
    .config('spark.sql.shuffle.partitions', '8')
    .config('spark.sql.legacy.parquet.nanosAsLong', 'true') #compatibiltiy with parquet timestamps (nano vs microsecond)
    .getOrCreate()
)
spark.sparkContext.setLogLevel('INFO') #print general information, warnings, and errors

#2. Load HDFS dataset
#df = spark.read.parquet(HDFS_INPUT)
df = (spark.read.option("basePath", HDFS_INPUT).parquet(f"{HDFS_INPUT}/symbol=AAPL/year=2016"))
df.printSchema() #print schema
df.show(5, truncate=False) #print 5 records 

#3. Validation, cleaning
important_features = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]

#Count null values
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in important_features]).show()

#Count duplicate timestamp bars
duplicates = (df.groupBy("symbol", "timestamp").count().filter(F.col("count") > 1))
print("Duplicate timestamp groups:", duplicates.count())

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
    (F.col("low") <= F.least("open", "high", "close"))
)

#Drop duplicate records of minute bars
df_clean = df_clean.dropDuplicates(["symbol", "timestamp"])

#Compare record counts
original_count = df.count()
clean_count = df_clean.count()

print(f"Original records: {original_count:,}")
print(f"Cleaned records: {clean_count:,}")
print(f"Removed records: {original_count - clean_count:,}")

#Display cleaned records
df_clean.show(5, truncate=False)