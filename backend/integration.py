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

#3. 