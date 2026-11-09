r"""Read-only checks for the prepared CSV and Spark Parquet datasets.

Run from PowerShell with the project's virtual environment and Java 17:
    .\.venv\Scripts\python.exe scripts\check_processed_data.py --java-home E:\

CSV columns stay strings to preserve identifiers without numeric inference.
No dataset is written, repaired, deduplicated, or used to train a model.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from pyspark.sql import DataFrame, SparkSession, functions as F


ROOT = Path(__file__).resolve().parents[1]
CHECK_COLUMNS = ("id", "label", "group")


def missing(column):
    return column.isNull() | (F.trim(column.cast("string")) == "")


def quoted(name: str):
    return F.col("`" + name.replace("`", "``") + "`")


def check_parquet_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing Parquet directory: {directory}")
    if (directory / directory.name).exists():
        raise ValueError(f"Doubly nested Parquet directory: {directory}")
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise ValueError(f"No .parquet data files in {directory}")
    if any(path.parent != directory for path in directory.rglob("*.parquet")):
        raise ValueError(f"Unexpected nested .parquet files in {directory}")
    for path in files:
        if not path.is_file() or path.stat().st_size < 12:
            raise ValueError(f"Invalid Parquet file: {path}")
        with path.open("rb") as handle:
            start = handle.read(4)
            handle.seek(-4, os.SEEK_END)
            end = handle.read(4)
        if start != b"PAR1" or end != b"PAR1":
            raise ValueError(f"Invalid Parquet header/footer: {path}")
    print(f"{directory.name}: {len(files)} Parquet files; headers/footers OK")
    return files


def inspect_dataset(name: str, frame: DataFrame, issues: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    frame.printSchema()
    # Hash every column to force a full read, rather than only footer row counts.
    metrics = [
        F.count(F.lit(1)).alias("rows"),
        F.min(F.xxhash64(*[quoted(column) for column in frame.columns])).alias(
            "scan_fingerprint"
        ),
    ]
    present = [column for column in CHECK_COLUMNS if column in frame.columns]
    for column in present:
        metrics.append(
            F.count(F.when(missing(quoted(column)), 1)).alias(f"{column}_missing")
        )
    stats = frame.agg(*metrics).first().asDict()
    print(f"Rows: {stats['rows']}; columns: {len(frame.columns)}")
    print("Full-column Parquet/CSV scan: OK")
    if stats["rows"] == 0:
        issues.append(f"{name}: empty dataset")

    for column in CHECK_COLUMNS:
        if column not in present:
            print(f"{column}: absent (checks skipped)")
            continue
        count = stats[f"{column}_missing"]
        print(f"{column}: null/blank={count}")
        if count:
            issues.append(f"{name}: {column} has {count} null/blank values")
        if column in ("label", "group"):
            print(f"{column} distribution:")
            frame.groupBy(column).count().orderBy(column).show(100, truncate=False)

    if "id" in present:
        duplicates = (
            frame.where(~missing(F.col("id")))
            .groupBy("id")
            .count()
            .where(F.col("count") > 1)
        )
        duplicate_stats = duplicates.agg(
            F.count(F.lit(1)).alias("ids"),
            F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).alias("extra_rows"),
        ).first()
        print(
            f"Duplicate IDs within dataset: {duplicate_stats['ids']}; "
            f"extra rows: {duplicate_stats['extra_rows']}", flush=True
        )
        if duplicate_stats["ids"]:
            issues.append(f"{name}: {duplicate_stats['ids']} duplicate IDs")


def id_set(frame: DataFrame) -> DataFrame:
    return (
        frame.where(~missing(F.col("id")))
        .select(F.col("id").cast("string").alias("id"))
        .distinct()
    )


def compare_datasets(frames: dict[str, DataFrame], issues: list[str]) -> None:
    print("\n=== ID comparisons (distinct, non-null, non-blank) ===", flush=True)
    a, b = frames["features_A_final.parquet"], frames["features_B_final.parquet"]
    if "id" in a.columns and "id" in b.columns:
        ids_a, ids_b = id_set(a), id_set(b)
        print(f"Shared A/B IDs: {ids_a.join(ids_b, 'id', 'inner').count()}")
        only_a = ids_a.join(ids_b, 'id', 'left_anti').count()
        only_b = ids_b.join(ids_a, 'id', 'left_anti').count()
        print(f"IDs only in A: {only_a}")
        print(f"IDs only in B: {only_b}")
        if only_a or only_b:
            issues.append(f"A/B ID sets differ: only A={only_a}; only B={only_b}")
    else:
        print("A/B ID comparison skipped: id column missing")

    accounts = frames["accounts_final.csv"]
    if "id" not in accounts.columns:
        return
    account_ids = id_set(accounts)
    for name, frame in frames.items():
        if name == "accounts_final.csv" or "id" not in frame.columns:
            continue
        ids = id_set(frame)
        unknown = ids.join(account_ids, "id", "left_anti").count()
        absent = account_ids.join(ids, "id", "left_anti").count()
        print(f"{name}: IDs outside accounts={unknown}; accounts IDs absent={absent}")
        if unknown:
            issues.append(f"{name}: {unknown} IDs not found in accounts")
        if absent:
            issues.append(f"{name}: {absent} accounts IDs absent")
        feature_rows = frame.withColumn("id", F.col("id").cast("string")).alias("f")
        account_rows = accounts.withColumn("id", F.col("id").cast("string")).alias("a")
        joined = feature_rows.join(account_rows, "id", "inner")
        for column in ("label", "group"):
            if column in frame.columns and column in accounts.columns:
                conflicts = joined.where(
                    ~F.col(f"f.{column}").cast("string").eqNullSafe(
                        F.col(f"a.{column}").cast("string")
                    )
                ).count()
                print(f"{name}: {column} conflicts with accounts={conflicts}")
                if conflicts:
                    issues.append(f"{name}: {conflicts} {column} conflicts with accounts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--java-home", type=Path, help="JDK directory, e.g. E:\\")
    args = parser.parse_args()
    if args.java_home:
        java_home = args.java_home.resolve()
        java_name = "java.exe" if os.name == "nt" else "java"
        if not (java_home / "bin" / java_name).is_file():
            parser.error(f"Java executable not found under {java_home / 'bin'}")
        os.environ["JAVA_HOME"] = str(java_home)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    directory = args.processed_dir.resolve()
    print(f"Python: {sys.executable}\nProcessed directory: {directory}", flush=True)
    csv_path = directory / "accounts_final.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    parquet_files = {
        name: check_parquet_files(directory / name)
        for name in ("features_A_final.parquet", "features_B_final.parquet")
    }

    temporary = ROOT / "spark_tmp"
    temporary.mkdir(exist_ok=True)
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("CheckProcessedData")
        .config("spark.driver.memory", "1g")
        .config("spark.local.dir", str(temporary))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.files.ignoreCorruptFiles", "false")
        .config("spark.sql.files.ignoreMissingFiles", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    issues: list[str] = []
    try:
        java_version = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
        print(f"Spark: {spark.version}; Java: {java_version}", flush=True)
        frames = {
            "accounts_final.csv": spark.read.option("header", True)
            .option("inferSchema", False)
            .option("mode", "FAILFAST")
            .csv(csv_path.as_uri()),
        }
        for name, files in parquet_files.items():
            # Enumerate locally: directory listing through Hadoop on Windows
            # requires native Hadoop DLLs even for a read-only local dataset.
            frames[name] = spark.read.option("mergeSchema", True).parquet(
                *[path.as_uri() for path in files]
            )
        for name, frame in frames.items():
            inspect_dataset(name, frame, issues)
        compare_datasets(frames, issues)
        print("\n=== Validation result ===")
        if issues:
            for issue in issues:
                print(f"ISSUE: {issue}")
            return 1
        print("PASS: no data-quality issues detected by these checks.")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
