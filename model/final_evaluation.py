"""
Phase 4.5: Final evaluation of trained DT models

Input: /stocks/processed/features
Models: model/final/
Output: frontend/data/model_metrics.json
"""

import json
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator
)
from pyspark.ml.functions import vector_to_array

HDFS_FEATURES = "hdfs://localhost:9000/stocks/processed/features"

MODEL_DIR = Path(__file__).resolve().parent / "final"
OUTPUT = Path(__file__).resolve().parent.parent / "frontend" / "data" / "model_metrics.json"

spark = (
    SparkSession.builder
    .appName("stock_final_evaluation")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

#1. Read testing data
df = spark.read.parquet(HDFS_FEATURES)
test = df.filter(F.col("split") == "test")

#2. Load trained models
classifier_model = PipelineModel.load((MODEL_DIR / "classifier").as_uri())
regressor_model = PipelineModel.load((MODEL_DIR / "regressor").as_uri())

#3. Evaluate classification
classification_predictions = classifier_model.transform(test)

auc = BinaryClassificationEvaluator(
    labelCol="direction_5d",
    metricName="areaUnderROC"
).evaluate(classification_predictions)

accuracy = MulticlassClassificationEvaluator(
    labelCol="direction_5d",
    metricName="accuracy"
).evaluate(classification_predictions)

#4. Evaluate regression
regression_predictions = regressor_model.transform(test)

rmse = RegressionEvaluator(
    labelCol="return_5d_percent",
    metricName="rmse"
).evaluate(regression_predictions)

mae = RegressionEvaluator(
    labelCol="return_5d_percent",
    metricName="mae"
).evaluate(regression_predictions)

#5. Calculate baseline metrics
baseline = test.agg(
    F.avg("direction_5d").alias("positive_rate"),
    F.sqrt(F.avg(F.pow(F.col("return_5d_percent"), 2))).alias("zero_return_rmse"),
    F.avg(F.abs(F.col("return_5d_percent"))).alias("zero_return_mae")
).first()

majority_accuracy = max(baseline["positive_rate"], 1.0 - baseline["positive_rate"])

#6. Display results
print(f"Testing Classification AUC: {auc:.4f}")
print(f"Testing Classification Accuracy: {accuracy:.4f}")
print(f"Majority-Class Accuracy Baseline: {majority_accuracy:.4f}")

print(f"Testing Regression RMSE: {rmse:.4f}")
print(f"Testing Regression MAE: {mae:.4f}")
print(f"Zero-Return RMSE Baseline: {baseline['zero_return_rmse']:.4f}")
print(f"Zero-Return MAE Baseline: {baseline['zero_return_mae']:.4f}")

#7. Confusion matrix
confusion_rows = (
    classification_predictions
    .groupBy("direction_5d", "prediction")
    .count()
    .collect()
)

cm = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}

for row in confusion_rows:
    actual = int(row["direction_5d"])
    predicted = int(row["prediction"])
    count = row["count"]

    if actual == 0 and predicted == 0:
        cm["tn"] = count
    elif actual == 0 and predicted == 1:
        cm["fp"] = count
    elif actual == 1 and predicted == 0:
        cm["fn"] = count
    else:
        cm["tp"] = count


#8. ROC curve - Group prediction probabilities into 101 bins
roc_bins = (
    classification_predictions
    .select(
        F.col("direction_5d").cast("int").alias("actual"),
        F.least(
            F.lit(100),
            F.greatest(
                F.lit(0),
                F.floor(vector_to_array("probability")[1] * 100)
            )
        ).cast("int").alias("score_bin")
    )
    .groupBy("score_bin")
    .agg(
        F.sum(F.when(F.col("actual") == 1, 1).otherwise(0)).alias("positive"),
        F.sum(F.when(F.col("actual") == 0, 1).otherwise(0)).alias("negative")
    )
    .collect()
)

total_positive = sum(row["positive"] for row in roc_bins)
total_negative = sum(row["negative"] for row in roc_bins)

roc_points = [{"fpr": 0.0, "tpr": 0.0}]

if total_positive > 0 and total_negative > 0:
    cumulative_positive = 0
    cumulative_negative = 0

    for row in sorted(roc_bins, key=lambda row: row["score_bin"], reverse=True):
        cumulative_positive += row["positive"]
        cumulative_negative += row["negative"]

        roc_points.append({
            "fpr": cumulative_negative / total_negative,
            "tpr": cumulative_positive / total_positive
        })


#9. Feature importance
FEATURE_COLUMNS = [
    "return_1d_percent",
    "close_vs_mov_avg_5_percent",
    "close_vs_mov_avg_20_percent",
    "SD_20d_percent",
    "volume_ratio_20d",
    "intraday_range_percent"
]

feature_importance = {}

for name, pipeline in [
    ("classifier", classifier_model),
    ("regressor", regressor_model)
]:
    model = pipeline.stages[-1]

    feature_importance[name] = [
        {"feature": feature, "importance": float(score)}
        for feature, score in zip(FEATURE_COLUMNS, model.featureImportances)
    ]

#10. Save evaluation results
metrics = {
    "test_records": test.count(),
    "classification": {
        "auc": auc,
        "accuracy": accuracy,
        "baseline_accuracy": majority_accuracy
    },
    "regression": {
        "rmse": rmse,
        "mae": mae,
        "baseline_rmse": baseline["zero_return_rmse"],
        "baseline_mae": baseline["zero_return_mae"]
    },
    "confusion_matrix": cm,
    "roc_curve": roc_points,
    "feature_importance": feature_importance
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print(f"Final test metrics saved to {OUTPUT}")

spark.stop()