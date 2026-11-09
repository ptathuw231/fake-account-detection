"""Read-only binary evaluation and explicitly draft result artifacts for TV2.

The positive class is always fake (1). Precision, recall and F1 come from the
binary confusion matrix, rather than Spark's weighted multiclass averages.
No function fits a model or changes an input dataset.
"""

from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
import math
import os
from numbers import Integral
from pathlib import Path
from typing import Any

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import VectorUDT
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import NumericType


ROOT = Path(__file__).resolve().parents[1]
# Keep matplotlib's writable font cache inside the ignored project scratch
# directory, including when the Windows user profile is read-only.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "spark_tmp" / "matplotlib"))
DRAFT_ROOT = ROOT / "results" / "draft"
RESULT_COLUMNS = (
    "feature_set", "model", "params", "accuracy", "precision_fake",
    "recall_fake", "f1_fake", "auc", "train_time_s",
)


def _count_when(condition, name: str):
    return F.count(F.when(condition, F.lit(1))).alias(name)


def evaluate_binary(predictions: DataFrame) -> dict[str, float | int]:
    """Evaluate predictions with label/prediction 0 or 1 and fake as positive.

    ``rawPrediction`` must contain a finite scalar score or a finite two-class
    Spark ML vector. Test data must be nonempty and contain both true labels;
    otherwise ROC AUC would not be a meaningful binary comparison. Scalar
    scores, and vector element 1, must increase toward the fake class.

    All data checks and confusion counts use Spark expressions. Only the
    resulting aggregate counts and evaluator result are brought to Python.
    A model predicting no positives receives precision_fake=0 and f1_fake=0.
    """
    required = {"label", "prediction", "rawPrediction"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
    if len(predictions.columns) != len(set(predictions.columns)):
        raise ValueError("Duplicate column names make evaluation ambiguous")
    for name in ("label", "prediction"):
        if not isinstance(predictions.schema[name].dataType, NumericType):
            raise TypeError(f"{name} must have a numeric Spark type")

    score_type = predictions.schema["rawPrediction"].dataType
    score_is_vector = isinstance(score_type, VectorUDT)
    if not score_is_vector and not isinstance(score_type, NumericType):
        raise TypeError("rawPrediction must be a numeric score or Spark ML vector")

    score = F.col("rawPrediction")
    frame = predictions.select(
        F.col("label").cast("double").alias("label"),
        F.col("prediction").cast("double").alias("prediction"),
        (score if score_is_vector else score.cast("double")).alias("rawPrediction"),
    )
    label, prediction = F.col("label"), F.col("prediction")
    bad_label = label.isNull() | F.isnan(label) | ~label.isin(0.0, 1.0)
    bad_prediction = (prediction.isNull() | F.isnan(prediction)
                      | ~prediction.isin(0.0, 1.0))
    checks = [
        F.count("*").alias("n_test"),
        _count_when(bad_label, "bad_label"),
        _count_when(bad_prediction, "bad_prediction"),
        _count_when(F.col("rawPrediction").isNull(), "null_scores"),
        _count_when((label == 0.0) & (prediction == 0.0), "tn"),
        _count_when((label == 0.0) & (prediction == 1.0), "fp"),
        _count_when((label == 1.0) & (prediction == 0.0), "fn"),
        _count_when((label == 1.0) & (prediction == 1.0), "tp"),
    ]
    counts = frame.agg(*checks).first().asDict()
    if counts["n_test"] == 0:
        raise ValueError("Cannot evaluate an empty test dataset")
    if counts["bad_label"] or counts["bad_prediction"]:
        raise ValueError(
            "label and prediction must contain only finite 0/1 values: "
            f"invalid labels={counts['bad_label']}, "
            f"invalid predictions={counts['bad_prediction']}"
        )
    if counts["null_scores"]:
        raise ValueError(f"rawPrediction contains {counts['null_scores']} null scores")
    if not (counts["tn"] + counts["fp"]) or not (counts["tp"] + counts["fn"]):
        raise ValueError("Test labels must include both genuine (0) and fake (1) for ROC AUC")

    score = F.col("rawPrediction")
    if score_is_vector:
        scores = vector_to_array(score)
        bad_score = ((F.size(scores) != 2)
                     | F.exists(scores, lambda value: value.isNull() | F.isnan(value)
                                | (F.abs(value) == float("inf"))))
    else:
        bad_score = F.isnan(score) | (F.abs(score) == float("inf"))
    invalid_scores = frame.agg(_count_when(bad_score, "invalid_scores")).first()["invalid_scores"]
    if invalid_scores:
        raise ValueError(f"rawPrediction contains {invalid_scores} nonfinite or invalid-size scores")

    tn, fp, fn, tp = (int(counts[name]) for name in ("tn", "fp", "fn", "tp"))
    n_test = int(counts["n_test"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = float(BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC",
        numBins=0,
    ).evaluate(frame))
    if not math.isfinite(auc) or not 0.0 <= auc <= 1.0:
        raise ValueError(f"ROC AUC evaluator returned an invalid result: {auc}")
    return {
        "accuracy": (tn + tp) / n_test,
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": f1,
        "auc": auc,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n_test": n_test,
    }


def _write_exact(path: Path, content: bytes) -> Path:
    """Reuse byte-identical artifacts; refuse to replace differing content."""
    if path.exists():
        if path.is_file() and path.read_bytes() == content:
            return path
        raise FileExistsError(f"Refusing to overwrite a different artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)
    return path


def danh_gia(pred: DataFrame) -> dict[str, float]:
    """Notebook-compatible wrapper exposing the five contract metrics."""
    result = evaluate_binary(pred)
    return {name: float(result[name]) for name in
            ("accuracy", "precision_fake", "recall_fake", "f1_fake", "auc")}


def plot_confusion_matrix(metrics: dict, output: Path, title: str) -> Path:
    """Save a confusion matrix using Agg, visibly marked as a draft experiment.

    Rows are true labels and columns are predictions, ordered genuine=0,
    fake=1. The caller should identify the milestone (for example M3) in title
    and choose a unique run directory for the output artifact.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    counts = []
    for name in ("tn", "fp", "fn", "tp"):
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"Confusion count {name} must be a nonnegative integer")
        counts.append(int(value))
    if sum(counts) == 0:
        raise ValueError("Cannot plot an empty confusion matrix")
    if "n_test" in metrics and metrics["n_test"] != sum(counts):
        raise ValueError("Confusion counts do not sum to n_test")
    matrix = [counts[:2], counts[2:]]
    figure = Figure(figsize=(5.8, 4.8), tight_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(1, 1, 1)
    image = axes.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axes, label="Accounts")
    axes.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Genuine (0)", "Fake (1)"],
        yticklabels=["Genuine (0)", "Fake (1)"],
        xlabel="Predicted label", ylabel="True label",
        title=f"{title}\nDRAFT / CHẠY NHÁP",
    )
    threshold = max(counts) / 2.0
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            axes.text(column, row, f"{value:,}", ha="center", va="center",
                      color="white" if value > threshold else "black", fontsize=13)
    buffer = BytesIO()
    path = Path(output)
    try:
        figure.savefig(buffer, format=path.suffix.lstrip(".").lower() or "png", dpi=160)
        return _write_exact(path, buffer.getvalue())
    finally:
        figure.clear()
        buffer.close()


def write_metrics_csv(rows: list[dict], path: Path) -> None:
    """Write exactly the contract's nine result columns under results/draft.

    Additional confusion counts in row dictionaries are intentionally omitted.
    Dictionary/list params become deterministic JSON. Existing differing files
    are preserved: callers must choose a new run directory for a new result.
    """
    destination = Path(path).resolve()
    try:
        relative = destination.relative_to(DRAFT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Draft metrics must be written under {DRAFT_ROOT}") from exc
    if not relative.parts:
        raise ValueError("A CSV filename beneath results/draft is required")
    if not rows:
        raise ValueError("Refusing to write an empty metrics CSV")

    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        missing = set(RESULT_COLUMNS).difference(row)
        if missing:
            raise ValueError(f"Metrics row {index} is missing columns: {sorted(missing)}")
        record = {name: row[name] for name in RESULT_COLUMNS}
        for name in ("feature_set", "model"):
            if not isinstance(record[name], str) or not record[name].strip():
                raise ValueError(f"Metrics row {index}: {name} must be a nonempty string")
        if not isinstance(record["params"], str):
            record["params"] = json.dumps(record["params"], ensure_ascii=False,
                                          sort_keys=True, allow_nan=False)
        for name in RESULT_COLUMNS[3:]:
            value = float(record[name])
            valid_range = value >= 0.0 if name == "train_time_s" else 0.0 <= value <= 1.0
            if not math.isfinite(value) or not valid_range:
                raise ValueError(f"Metrics row {index}: invalid {name}={value}")
            record[name] = value
        normalized.append(record)

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESULT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(normalized)
    _write_exact(destination, buffer.getvalue().encode("utf-8"))
