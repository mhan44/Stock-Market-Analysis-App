"""
Phase 5: Generate five-trading-session predictions using saved MLlib models

Input: hdfs://localhost:9000/stocks/processed/daily
Models: model/final/classifier, model/final/regressor
Output: frontend/data/predictions.csv
"""

import csv
from pathlib import Path
from pyspark import StorageLevel
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import PipelineModel

HDFS_DAILY = "hdfs://localhost:9000/stocks/processed/daily"

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "model" / "final"
OUTPUT = PROJECT_DIR / "frontend" / "data" / "predictions.csv"

spark = (
    SparkSession.builder
    .appName("stock_prediction_inference")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

#1. Read data
daily = spark.read.parquet(HDFS_DAILY)

chronological = Window.partitionBy("symbol").orderBy("trade_date")
last_5 = chronological.rowsBetween(-4, 0)
last_20 = chronological.rowsBetween(-19, 0)
prev_20 = chronological.rowsBetween(-20, -1)

latest_first = Window.partitionBy("symbol").orderBy(F.col("trade_date").desc())

#2. Generate the same features used during model training
features = (
    daily
    .withColumn("previous_close", F.lag("close", 1).over(chronological))
    .withColumn("return_1d_percent", 100.0 * (F.col("close") / F.col("previous_close") - 1.0))
    .withColumn("mov_avg_5", F.avg("close").over(last_5))
    .withColumn("mov_avg_20", F.avg("close").over(last_20))
    .withColumn("n_mov_avg_5", F.count("close").over(last_5))
    .withColumn("n_mov_avg_20", F.count("close").over(last_20))
    .withColumn("close_vs_mov_avg_5_percent", 100.0 * (F.col("close") / F.col("mov_avg_5") - 1.0))
    .withColumn("close_vs_mov_avg_20_percent", 100.0 * (F.col("close") / F.col("mov_avg_20") - 1.0))
    .withColumn("SD_20d_percent", F.stddev_samp("return_1d_percent").over(last_20))
    .withColumn("validate_20d", F.count("return_1d_percent").over(last_20))
    .withColumn("avg_volume_prev20", F.avg("volume").over(prev_20))
    .withColumn("n_volume_prev20", F.count("volume").over(prev_20))
    .withColumn("volume_ratio_20d", F.when(F.col("avg_volume_prev20") > 0, F.col("volume") / F.col("avg_volume_prev20")))
    .withColumn("intraday_range_percent", 100.0 * (F.col("high") - F.col("low")) / F.col("open"))
)

#3. Select the latest available session per stock
FEATURE_COLUMNS = [
    "return_1d_percent",
    "close_vs_mov_avg_5_percent",
    "close_vs_mov_avg_20_percent",
    "SD_20d_percent",
    "volume_ratio_20d",
    "intraday_range_percent"
]

latest = (
    features
    .withColumn("latest_rank", F.row_number().over(latest_first))
    .filter(
        (F.col("latest_rank") == 1)
        & (F.col("n_mov_avg_5") == 5)
        & (F.col("n_mov_avg_20") == 20)
        & (F.col("validate_20d") == 20)
        & (F.col("n_volume_prev20") == 20)
        & (F.col("avg_volume_prev20") > 0)
        & (F.col("close") > 0)
    )
    .select("symbol", "trade_date", "close", *FEATURE_COLUMNS)
)

for column in FEATURE_COLUMNS:
    latest = latest.filter(
        F.col(column).isNotNull()
        & ~F.isnan(F.col(column))
        & (F.abs(F.col(column)) != float("inf"))
    )

latest = latest.persist(StorageLevel.MEMORY_AND_DISK)

print("Stocks available for inference:", latest.count())

#4. Load trained models
classifier_model = PipelineModel.load(
    (MODEL_DIR / "classifier").as_uri()
)

regressor_model = PipelineModel.load(
    (MODEL_DIR / "regressor").as_uri()
)

#5. Generate classification predictions
classification_predictions = (
    classifier_model.transform(latest)
    .select(
        "symbol",
        F.col("prediction").alias("predicted_direction")
    )
)

#6. Generate regression predictions
regression_predictions = (
    regressor_model.transform(latest)
    .select(
        "symbol",
        F.col("trade_date").alias("prediction_date"),
        F.col("close").alias("last_close"),
        F.col("prediction").alias("predicted_return_5d_percent")
    )
)

#7. Combine model outputs and estimate future closing price
predictions = (
    regression_predictions
    .join(classification_predictions, on="symbol", how="inner")
    .withColumn(
        "predicted_close_5d",
        F.col("last_close") * (
            1.0 + F.col("predicted_return_5d_percent") / 100.0
        )
    )
    .select(
        "symbol",
        "prediction_date",
        "last_close",
        "predicted_direction",
        "predicted_return_5d_percent",
        "predicted_close_5d"
    )
)

#8. Export predictions to local CSV for the application
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

columns = [
    "symbol",
    "prediction_date",
    "last_close",
    "predicted_direction",
    "predicted_return_5d_percent",
    "predicted_close_5d"
]

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()

    for row in predictions.orderBy("symbol").toLocalIterator():
        writer.writerow(row.asDict())

print(f"Predictions saved to {OUTPUT}")

latest.unpersist()
spark.stop()