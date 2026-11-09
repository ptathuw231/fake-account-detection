"""Reproducible account splits and CV folds without changing source data.

The holdout follows section 5.6 of the team's Project 19 guide: run sklearn's
``train_test_split`` on account keys, stratifying by group (groups smaller than
10 use ``nhom_nho_<label>``). Only keys are collected on the driver; feature
tables and all preprocessing remain in Spark. Keys are sorted by id first so
the result is independent of Parquet partition/file traversal order.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType


ID_SCHEMA = StructType(
    [StructField("id", StringType(), False), StructField("group", StringType(), False)]
)


def _require_columns(frame: DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}")


def _valid_keys(frame: DataFrame, name: str) -> tuple[DataFrame, int]:
    """Return checked, unmodified account keys; invalid input is an error."""
    _require_columns(frame, ("id", "group"), name)
    for column in ("id", "group"):
        if not isinstance(frame.schema[column].dataType, StringType):
            raise ValueError(f"{name}: {column} must have the contract's string type")
    keys = frame.select("id", "group")
    invalid = keys.where(
        F.col("id").isNull()
        | F.col("group").isNull()
        | (F.length(F.trim(F.col("id"))) == 0)
        | (F.length(F.trim(F.col("group"))) == 0)
    ).count()
    if invalid:
        raise ValueError(f"{name}: {invalid} null/empty id or group rows")
    counts = keys.agg(
        F.count(F.lit(1)).alias("rows"), F.countDistinct("id").alias("unique_ids")
    ).first()
    count = int(counts["rows"])
    if int(counts["unique_ids"]) != count:
        raise ValueError(f"{name}: duplicate account IDs")
    return keys, count


def _group_summary(accounts: DataFrame, train: DataFrame, test: DataFrame) -> list[dict[str, Any]]:
    rows = (
        accounts.groupBy("group").count().withColumnRenamed("count", "total")
        .join(train.groupBy("group").count().withColumnRenamed("count", "train"), "group", "left")
        .join(test.groupBy("group").count().withColumnRenamed("count", "test"), "group", "left")
        .fillna(0, subset=["train", "test"])
        .orderBy("group")
        .collect()
    )
    return [
        {
            "group": row["group"],
            "total": int(row["total"]),
            "train": int(row["train"]),
            "test": int(row["test"]),
            "train_fraction": int(row["train"]) / int(row["total"]),
        }
        for row in rows
    ]


def stratified_account_split(
    accounts: DataFrame, train_fraction: float = 0.8, seed: int = 42
) -> tuple[DataFrame, DataFrame, list[dict[str, Any]]]:
    """Split official account keys according to the group's guide, section 5.6.

    ``test_size=1-train_fraction`` uses sklearn's ceiling for the test count:
    10,197 accounts at 80/20 produce 8,157 train and 2,040 test accounts.
    ``label`` is used only to stratify groups below 10 accounts and is never
    returned as a feature or written to the split CSVs.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    keys, count = _valid_keys(accounts, "accounts")
    if count < 2:
        raise ValueError("At least two accounts are required for a train/test split")
    group_counts = {row["group"]: int(row["count"]) for row in keys.groupBy("group").count().collect()}
    has_small_group = any(size < 10 for size in group_counts.values())
    selected = ["id", "group"]
    if has_small_group:
        _require_columns(accounts, ("label",), "accounts with a group smaller than 10")
        if accounts.where(F.col("label").isNull() | ~F.col("label").isin(0, 1)).count():
            raise ValueError("Small-group stratification requires non-null binary labels")
        selected.append("label")
    rows = accounts.select(*selected).orderBy("id").collect()
    strata = [
        row["group"]
        if group_counts[row["group"]] >= 10
        else f"nhom_nho_{int(row['label'])}"
        for row in rows
    ]

    # Imported here so existing saved splits can still be inspected without sklearn.
    from sklearn.model_selection import train_test_split

    try:
        train_indexes, test_indexes = train_test_split(
            list(range(count)),
            test_size=1.0 - train_fraction,
            stratify=strata,
            random_state=int(seed),
        )
    except ValueError as error:
        raise ValueError(f"Guide section 5.6 stratified account split is infeasible: {error}") from error
    spark = accounts.sparkSession
    train = spark.createDataFrame([(rows[i]["id"], rows[i]["group"]) for i in train_indexes], ID_SCHEMA)
    test = spark.createDataFrame([(rows[i]["id"], rows[i]["group"]) for i in test_indexes], ID_SCHEMA)
    validation = validate_split(accounts, train, test)
    return train, test, validation["groups"]


def assign_cv_folds(train: DataFrame, num_folds: int = 3, seed: int = 42) -> DataFrame:
    """Assign deterministic round-robin folds within each group in Spark.

    Folds are built solely from the training set. They preserve all original
    columns, adding ``cv_fold`` in [0, num_folds). Each validation fold must
    contain both binary labels when a label column is available.
    """
    if num_folds < 2 or int(num_folds) != num_folds:
        raise ValueError("num_folds must be an integer >= 2")
    if "cv_fold" in train.columns:
        raise ValueError("train already contains cv_fold; refusing to overwrite it")
    _valid_keys(train, "training data for CV")
    window = Window.partitionBy("group").orderBy(F.xxhash64(F.lit(int(seed)), F.col("id")), F.col("id"))
    folded = train.withColumn("cv_fold", ((F.row_number().over(window) - 1) % int(num_folds)).cast("int"))
    observed_folds = {int(row["cv_fold"]) for row in folded.select("cv_fold").distinct().collect()}
    if observed_folds != set(range(int(num_folds))):
        raise ValueError(f"Not all {num_folds} CV folds contain accounts")
    if "label" in train.columns:
        if train.where(F.col("label").isNull() | ~F.col("label").isin(0, 1)).count():
            raise ValueError("Cross-validation requires non-null binary labels 0/1")
        counts = folded.groupBy("cv_fold").agg(F.countDistinct("label").alias("labels")).collect()
        if any(int(row["labels"]) != 2 for row in counts):
            raise ValueError("Each CV validation fold must contain both labels 0 and 1")
    return folded


def validate_split(
    accounts: DataFrame,
    train_ids: DataFrame,
    test_ids: DataFrame,
    features_a: DataFrame | None = None,
    features_b: DataFrame | None = None,
) -> dict[str, Any]:
    """Raise on overlap, loss, extra IDs, duplicates or inconsistent groups.

    When supplied, A and B must each contain the complete official ID set;
    joining the same saved train/test keys to either must preserve the split
    counts. This verifies that all feature sets use the identical holdout.
    """
    official, total = _valid_keys(accounts, "official accounts")
    train, train_count = _valid_keys(train_ids, "train_ids")
    test, test_count = _valid_keys(test_ids, "test_ids")
    if not total or not train_count or not test_count:
        raise ValueError("Official accounts, train_ids and test_ids must all be nonempty")
    overlap = train.select("id").join(test.select("id"), "id", "inner").count()
    combined = train.unionByName(test)
    missing = official.select("id").join(combined.select("id"), "id", "left_anti").count()
    extra = combined.select("id").join(official.select("id"), "id", "left_anti").count()
    mismatch = combined.alias("split").join(official.alias("official"), "id").where(
        F.col("split.group") != F.col("official.group")
    ).count()
    problems = {"overlap": overlap, "missing": missing, "extra": extra, "group_mismatch": mismatch}
    if any(problems.values()) or train_count + test_count != total:
        raise ValueError(f"Invalid account split: {problems}; train={train_count}, test={test_count}, total={total}")

    feature_sets: dict[str, Any] = {}
    for name, frame in (("A", features_a), ("B", features_b)):
        if frame is None:
            continue
        feature_keys, feature_count = _valid_keys(frame, f"features_{name}")
        feature_missing = official.select("id").join(feature_keys.select("id"), "id", "left_anti").count()
        feature_extra = feature_keys.select("id").join(official.select("id"), "id", "left_anti").count()
        feature_mismatch = feature_keys.alias("features").join(official.alias("official"), "id").where(
            F.col("features.group") != F.col("official.group")
        ).count()
        used_train = feature_keys.join(train.select("id"), "id").count()
        used_test = feature_keys.join(test.select("id"), "id").count()
        if (
            feature_missing or feature_extra or feature_mismatch or feature_count != total
            or used_train != train_count or used_test != test_count
        ):
            raise ValueError(
                f"features_{name} does not match official split: count={feature_count}, "
                f"missing={feature_missing}, extra={feature_extra}, group_mismatch={feature_mismatch}, "
                f"train={used_train}, test={used_test}"
            )
        feature_sets[name] = {
            "rows": feature_count, "train": used_train, "test": used_test,
            "missing": 0, "extra": 0, "group_mismatch": 0,
        }
    return {
        "passed": True,
        "total": total,
        "train": train_count,
        "test": test_count,
        **problems,
        "groups": _group_summary(official, train, test),
        "feature_sets": feature_sets,
    }


def _read_csv_rows(path: Path) -> list[tuple[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["id", "group"]:
            raise ValueError(f"{path}: expected exactly the CSV columns id,group")
        rows = []
        for row in reader:
            if None in row or any(row.get(key) is None or not row[key].strip() for key in ("id", "group")):
                raise ValueError(f"{path}: invalid or incomplete CSV row")
            rows.append((row["id"], row["group"]))
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate IDs in saved split")
    return sorted(rows)


def write_id_csv(ids: DataFrame, path: Path) -> dict[str, Any]:
    """Write one sorted id,group CSV; preserve an existing identical file.

    Existing files with different logical contents are never overwritten.
    Spark directory writers are deliberately avoided on Windows.
    """
    path = Path(path)
    keys, count = _valid_keys(ids, "IDs to save")
    rows = [(row["id"], row["group"]) for row in keys.orderBy("id", "group").collect()]
    if path.exists():
        if not path.is_file() or _read_csv_rows(path) != rows:
            raise FileExistsError(f"Refusing to overwrite a different existing split: {path}")
        return {"path": str(path), "rows": count, "created": False, "unchanged": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["id", "group"])
        writer.writerows(rows)
    return {"path": str(path), "rows": count, "created": True, "unchanged": False}


def load_id_csv(spark: SparkSession, path: Path) -> DataFrame:
    """Read a saved key CSV with a fixed string schema, preserving Twitter IDs."""
    rows = _read_csv_rows(Path(path))
    return spark.createDataFrame(rows, ID_SCHEMA)
