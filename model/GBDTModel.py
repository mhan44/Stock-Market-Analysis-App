"""
Phase 4: Spark MLlib model training

Input: /stocks/processed/features

Models:
    GBTClassifier label = direction_5d
    GBTRegressor y = return_5d_percent
"""

from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator
)

HDFS_FEATURES = "hdfs://localhost:9000/stocks/processed/features"
HDFS_MODELS = "hdfs://localhost:9000/stocks/processed/models"
MODEL_DIR = "hdfs://localhost:9000/stocks/processed/models/final"
LOCAL_MODELS = Path(__file__).resolve().parent / "final"

spark = (
    SparkSession.builder
    .appName("stock_model_training")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.hadoop.dfs.replication", "1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

#1. Feature selection
FEATURE_COLUMNS = [
    "return_1d_percent",
    "close_vs_mov_avg_5_percent",
    "close_vs_mov_avg_20_percent",
    "SD_20d_percent",
    "volume_ratio_20d",
    "intraday_range_percent"
]

#2. Read feature dataset
df = spark.read.parquet(HDFS_FEATURES)

train = df.filter(F.col("split") == "train")
validation = df.filter(F.col("split") == "validation")
test = df.filter(F.col("split") == "test")

#3. Test sample
#train = train.sample(False, 0.03, seed=42)
#validation = validation.sample(False, 0.05, seed=42)
#print("Training records:", train.count())
#print("Validation records:", validation.count())

#4. Gradient-boosted tree classifier
classifier = GBTClassifier(
    labelCol="direction_5d",
    featuresCol="features",
    maxIter=10,
    maxDepth=3,
    maxMemoryInMB=64,
    subsamplingRate=0.8,
    seed=1
)

classifier_pipeline = Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLUMNS, outputCol="features"), classifier])

print("Training GBTClassifier...")
classifier_model = classifier_pipeline.fit(train)

#5. Evaluate classifier
classification_predictions = classifier_model.transform(validation)

auc = BinaryClassificationEvaluator(labelCol="direction_5d", metricName="areaUnderROC").evaluate(classification_predictions)
accuracy = MulticlassClassificationEvaluator(labelCol="direction_5d", metricName="accuracy").evaluate(classification_predictions)
print(f"Validation classification AUC: {auc:.4f}")
print(f"Validation classification accuracy: {accuracy:.4f}")

#6. Gradient-boosted tree regressor
#Experimental robust regression target
train_robust = train.withColumn(
    "return_5d_clipped",
    F.greatest(
        F.lit(-50.0),
        F.least(F.col("return_5d_percent"), F.lit(50.0))
    )
)

regressor = GBTRegressor(
    labelCol="return_5d_clipped",
    featuresCol="features",
    maxIter=10,
    maxDepth=3,
    maxMemoryInMB=64,
    subsamplingRate=0.8,
    seed=1
)

regressor_pipeline = Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLUMNS,outputCol="features"),regressor])

print("Training GBTRegressor...")
regressor_model = regressor_pipeline.fit(train_robust)

#7. Evaluate regressor
regression_predictions = regressor_model.transform(validation)

rmse = RegressionEvaluator(labelCol="return_5d_percent", metricName="rmse").evaluate(regression_predictions)
mae = RegressionEvaluator(labelCol="return_5d_percent", metricName="mae").evaluate(regression_predictions)
print(f"Validation regression RMSE: {rmse:.4f} percentage points")
print(f"Validation regression MAE: {mae:.4f} percentage points")

#8. Compare against simple baselines
baseline = validation.agg(
    F.avg("direction_5d").alias("positive_rate"),
    F.sqrt(
        F.avg(F.pow(F.col("return_5d_percent"), 2))
    ).alias("zero_return_rmse")
).first()

majority_accuracy = max(baseline["positive_rate"], 1.0 - baseline["positive_rate"])

print(f"Majority-class accuracy baseline: {majority_accuracy:.4f}")
print(f"Zero-return RMSE baseline: {baseline['zero_return_rmse']:.4f}")

#9. Final test after fine-tuning
#test_cls = classifier_model.transform(test)
#test_reg = regressor_model.transform(test)

#test_auc = BinaryClassificationEvaluator(labelCol="direction_5d", metricName="areaUnderROC").evaluate(test_cls)
#test_rmse = RegressionEvaluator(labelCol="return_5d_percent", metricName="rmse").evaluate(test_reg)
#print(f"Final test AUC: {test_auc:.4f}")
#print(f"Final test RMSE: {test_rmse:.4f}")

#10. Save models locally and in HDFS
classifier_model.write().overwrite().save(f"{MODEL_DIR}/classifier")
regressor_model.write().overwrite().save(f"{MODEL_DIR}/regressor")

LOCAL_MODELS.mkdir(parents=True, exist_ok=True)
classifier_model.write().overwrite().save((LOCAL_MODELS / "classifier").as_uri())
regressor_model.write().overwrite().save((LOCAL_MODELS / "regressor").as_uri())

print("Models saved locally.")

spark.stop()