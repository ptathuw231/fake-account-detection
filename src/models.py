"""TV2 model factories for the handed-over A/B feature contract.

The project guide fixes class weights once using the outer training set. Call
``add_class_weights(train)`` before ``CrossValidator.fit``. Median imputation
and LR scaling remain inside the Pipeline and are learned separately in each
CV training fold. Test data must never be used to fit any of these quantities.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Mapping, Sequence

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import NumericType


MODEL_NAMES = ("lr", "dt", "rf")
WEIGHT_COL = "class_weight"
FEATURE_VECTOR_COL = "__tv2_features"
SCALED_VECTOR_COL = "__tv2_scaled_features"
FORBIDDEN_FEATURES = frozenset(
    {
        "id", "group", "label", "test_set_1", "test_set_2", "crawled_at",
        "timestamp", "updated", "name", "screen_name", "description", "url",
        "n_tweets", WEIGHT_COL, "cv_fold",
    }
)


def load_feature_columns(root: Path) -> tuple[list[str], list[str]]:
    """Read the approved profile (12) and behavior (8) columns from the contract.

    Reject an ambiguous or changed contract instead of silently inferring model
    features from the input DataFrame. The second return value contains the
    eight behavior-only columns; B uses ``profile + behavior``.
    """
    contract = Path(root) / "hop_dong_du_lieu.txt"
    text = contract.read_text(encoding="utf-8-sig")

    def parse_section(name: str, expected: int) -> list[str]:
        marker = re.search(rf"^{name}\s*\([^\n]*\):\s*$", text, re.MULTILINE)
        if marker is None:
            raise ValueError(f"Cannot locate {name} in {contract}")
        columns: list[str] = []
        for line in text[marker.end():].splitlines():
            stripped = line.strip()
            if not stripped and not columns:
                continue
            if not re.fullmatch(r"[a-z][a-z0-9_]*(?:\s*,\s*[a-z][a-z0-9_]*)*,?", stripped):
                break
            columns.extend(item.strip() for item in stripped.rstrip(",").split(","))
        if len(columns) != expected or len(set(columns)) != expected:
            raise ValueError(
                f"{name}: expected {expected} unique columns, found {columns!r}. "
                "Review the contract before changing feature selection."
            )
        if FORBIDDEN_FEATURES.intersection(columns):
            raise ValueError(f"Forbidden feature in {name}: {columns!r}")
        return columns

    profile = parse_section("profile_cols", 12)
    behavior = parse_section("behavior_cols", 8)
    if set(profile).intersection(behavior):
        raise ValueError("Profile and behavior columns overlap in the contract")
    return profile, behavior


def _validated_features(feature_cols: Sequence[str]) -> list[str]:
    """Require exactly set A or B, with the ordering approved by the contract."""
    columns = list(feature_cols)
    profile, behavior = load_feature_columns(Path(__file__).resolve().parents[1])
    if columns not in (profile, profile + behavior):
        raise ValueError(
            "feature_cols must exactly match contract profile_cols (A, 12) or "
            "profile_cols + behavior_cols (B, 20), in contract order. "
            "Metadata, label and CV/weight columns cannot enter the assembler."
        )
    return columns


def _model_name(name: str) -> str:
    normalized = re.sub(r"[\s_-]", "", name.lower())
    aliases = {
        "lr": "lr", "logisticregression": "lr", "logistic": "lr",
        "dt": "dt", "decisiontree": "dt",
        "rf": "rf", "randomforest": "rf",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported model {name!r}; choose lr, dt or rf")
    return aliases[normalized]


def compute_class_weights(train: DataFrame, label_col: str = "label") -> dict[int, float]:
    """Compute ``w_c = N_train / (2 * n_c)`` from the outer TRAIN only.

    Both labels 0 and 1 must exist. The guide requires one fixed mapping shared
    across all CV folds, so this function belongs before CrossValidator.fit,
    after splitting the outer train/test sets. It does not modify source data.
    """
    if label_col not in train.columns:
        raise ValueError(f"Missing label column {label_col!r}")
    if not isinstance(train.schema[label_col].dataType, NumericType):
        raise ValueError(f"{label_col!r} must be numeric and contain only 0/1")
    counts: dict[int, int] = {}
    for row in train.groupBy(label_col).count().collect():
        label = row[label_col]
        if label is None or label not in (0, 1):
            raise ValueError(f"Invalid training label: {label!r}; expected 0/1")
        counts[int(label)] = int(row["count"])
    if set(counts) != {0, 1} or min(counts.values()) <= 0:
        raise ValueError(f"Training data must contain both binary classes: {counts}")
    total = sum(counts.values())
    return {label: total / (2.0 * count) for label, count in sorted(counts.items())}


def apply_class_weights(
    dataset: DataFrame,
    weights: Mapping[int, float],
    label_col: str = "label",
    weight_col: str = WEIGHT_COL,
) -> DataFrame:
    """Add the fixed TRAIN-derived weights with Spark SQL; use no Python UDF.

    The weight column is used by classifiers only. It is never assembled as a
    feature, and reported evaluation metrics are unweighted. Holdout prediction
    does not require this column; apply it only if weighted scoring is needed.
    """
    if label_col not in dataset.columns:
        raise ValueError(f"Missing label column {label_col!r}")
    if weight_col in dataset.columns:
        raise ValueError(f"Refusing to overwrite existing column {weight_col!r}")
    if set(weights) != {0, 1} or any(
        not math.isfinite(float(value)) or float(value) <= 0 for value in weights.values()
    ):
        raise ValueError("weights must contain finite positive values for labels 0 and 1")
    return dataset.withColumn(
        weight_col,
        F.when(F.col(label_col) == F.lit(0), F.lit(float(weights[0])))
        .when(F.col(label_col) == F.lit(1), F.lit(float(weights[1])))
        .otherwise(F.lit(None).cast("double")),
    )


def add_class_weights(train: DataFrame) -> tuple[DataFrame, dict[int, float]]:
    """Return outer TRAIN with ``class_weight`` and the reusable fixed mapping."""
    weights = compute_class_weights(train)
    return apply_class_weights(train, weights), weights


def build_pipeline(
    model_name: str,
    feature_cols: Sequence[str],
    seed: int = 42,
    smoke: bool = True,
) -> Pipeline:
    """Build the complete unfitted pipeline; LR alone uses StandardScaler.

    Supply outer-training data returned by ``add_class_weights`` when fitting.
    ``smoke=True`` uses modest iterations/forest sizes for M2/M3 code checks;
    it never subsamples rows. No learned preprocessing occurs in this factory.
    """
    columns = _validated_features(feature_cols)
    model_name = _model_name(model_name)
    imputed = [f"__tv2_imputed_{column}" for column in columns]
    stages = [
        Imputer(strategy="median", inputCols=columns, outputCols=imputed),
        VectorAssembler(inputCols=imputed, outputCol=FEATURE_VECTOR_COL, handleInvalid="error"),
    ]
    common = {"labelCol": "label", "weightCol": WEIGHT_COL}
    if model_name == "lr":
        stages.append(
            StandardScaler(
                inputCol=FEATURE_VECTOR_COL, outputCol=SCALED_VECTOR_COL,
                withStd=True, withMean=False,
            )
        )
        classifier = LogisticRegression(
            featuresCol=SCALED_VECTOR_COL, maxIter=40 if smoke else 100,
            regParam=0.1, elasticNetParam=0.0, standardization=False, **common,
        )
    elif model_name == "dt":
        classifier = DecisionTreeClassifier(
            featuresCol=FEATURE_VECTOR_COL, seed=seed, maxDepth=3,
            minInstancesPerNode=2, **common,
        )
    else:
        classifier = RandomForestClassifier(
            featuresCol=FEATURE_VECTOR_COL, seed=seed, numTrees=5 if smoke else 100,
            maxDepth=5, minInstancesPerNode=2, featureSubsetStrategy="sqrt", **common,
        )
    stages.append(classifier)
    return Pipeline(stages=stages)


def build_cross_validator(
    model_name: str,
    feature_cols: Sequence[str],
    seed: int = 42,
    num_folds: int = 3,
    smoke: bool = True,
    fold_col: str = "cv_fold",
) -> CrossValidator:
    """Select parameters by unweighted F1 of the fake class (label 1).

    For reproducible stratified CV, provide integer ``fold_col`` values in
    ``[0, num_folds)`` on weighted outer TRAIN. ``fold_col=''`` permits Spark's
    seeded random folds. Median/scaler are refit per CV training fold because
    CrossValidator wraps the entire Pipeline. No model is fitted here.
    """
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    model_name = _model_name(model_name)
    pipeline = build_pipeline(model_name, feature_cols, seed=seed, smoke=smoke)
    classifier = pipeline.getStages()[-1]
    grid = ParamGridBuilder()
    if model_name == "lr":
        grid.addGrid(classifier.regParam, [0.01, 0.1] if smoke else [0.0, 0.01, 0.1])
    elif model_name == "dt":
        grid.addGrid(classifier.maxDepth, [3, 5] if smoke else [5, 10])
    else:
        grid.addGrid(classifier.numTrees, [5, 10] if smoke else [50, 100])
        if not smoke:
            grid.addGrid(classifier.maxDepth, [5, 10])
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="fMeasureByLabel",
        metricLabel=1.0, beta=1.0,
    )
    return CrossValidator(
        estimator=pipeline, estimatorParamMaps=grid.build(), evaluator=evaluator,
        numFolds=num_folds, seed=seed, foldCol=fold_col, parallelism=1,
        collectSubModels=False,
    )
