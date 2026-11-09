#!/usr/bin/env python
r"""TV2: run M2/M3 model/CV smoke tests and prepare the shared M4 holdout.

  .\.venv\Scripts\python.exe scripts\run_ml_drafts.py --java-home E:\

No M4 classifier is fitted. All model metrics/images are explicitly draft
artifacts in results/draft/<run_id>, never the official results.csv.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyspark.ml.feature import ImputerModel, StandardScalerModel, VectorAssembler
from pyspark.sql import SparkSession, functions as F

from src.evaluate import evaluate_binary, plot_confusion_matrix, write_metrics_csv
from src.models import add_class_weights, build_cross_validator, build_pipeline, load_feature_columns
from src.splits import (assign_cv_folds, load_id_csv, stratified_account_split,
                        validate_split, write_id_csv)


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protected_snapshot(root: Path) -> dict[Path, str]:
    paths = [p for p in (root / "data").rglob("*") if p.is_file()]
    paths += [root / name for name in ("config.py", "hop_dong_du_lieu.txt", "ket_qua_kiem_tra.txt",
                                      "kiem_tra_du_lieu.py", "src/spark_session.py", ".gitignore")]
    paths += [p for p in (root / "notebooks").glob("*.ipynb") if p.name[:2] in ("00", "01", "02")]
    return {p: fingerprint(p) for p in paths if p.is_file()}


def new_run_directory(root: Path) -> Path:
    timestamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S_%f")
    path = root / "results" / "draft" / timestamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def create_training_spark(root: Path = ROOT, java_home: Path | None = None) -> SparkSession:
    if java_home is not None:
        executable = java_home / "bin" / ("java.exe" if os.name == "nt" else "java")
        if not executable.is_file():
            raise FileNotFoundError(f"Java not found: {executable}")
        os.environ["JAVA_HOME"] = str(java_home.resolve())
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    temporary = root / "spark_tmp"
    temporary.mkdir(exist_ok=True)
    spark = (SparkSession.builder.master("local[2]").appName("TV2_M2_M3_DRAFT_M4_SPLIT")
             .config("spark.driver.memory", "2g").config("spark.local.dir", str(temporary))
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", "4").config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.files.ignoreCorruptFiles", "false")
             .config("spark.sql.files.ignoreMissingFiles", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    java = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
    if sys.version_info[:2] != (3, 11) or spark.version != "3.5.3" or not java.startswith("17."):
        spark.stop()
        raise RuntimeError(f"Expected Python3.11/Spark3.5.3/Java17; got {sys.version.split()[0]}/{spark.version}/{java}")
    print(f"RUNTIME Python={sys.version.split()[0]} Spark={spark.version} Java={java}", flush=True)
    return spark


def read_parquet(spark: SparkSession, directory: Path):
    files = sorted(p for p in directory.glob("*.parquet") if p.is_file())
    if not files or (directory / directory.name).exists():
        raise FileNotFoundError(f"Missing/incorrectly nested Parquet: {directory}")
    # Avoid Hadoop NativeIO directory listing on this Windows environment.
    return spark.read.option("mergeSchema", True).parquet(*[p.as_uri() for p in files])


def labels(frame) -> dict[str, int]:
    counts = frame.groupBy("label").count().collect()
    if any(row.label is None or row.label not in (0, 1) for row in counts):
        raise ValueError("Labels must be exactly numeric 0/1; refusing to coerce fractional/invalid labels")
    return {str(int(row.label)): int(row["count"]) for row in counts}


def model_parameters(classifier) -> dict:
    names = ("regParam", "elasticNetParam", "maxIter", "standardization", "maxDepth",
             "numTrees", "minInstancesPerNode", "maxBins", "impurity", "seed")
    return {name: classifier.getOrDefault(classifier.getParam(name))
            for name in names if classifier.hasParam(name)}


def run_draft_stage(spark: SparkSession, root: Path, stage: str, run_dir: Path,
                    seed: int = 42) -> dict:
    """Fit three full pipelines and real 3-fold CV using an untouched holdout."""
    source_names = {"M2": "features_A_sample.parquet", "M3": "features_A_v1.parquet"}
    if stage not in source_names:
        raise ValueError("Only M2 and M3 may train in this draft runner")
    profile, _ = load_feature_columns(root)
    frame = read_parquet(spark, root / "data" / stage / source_names[stage]).withColumn("label", F.col("label").cast("double")).cache()
    result = {"stage": stage, "status": "FAIL", "scope": "DRAFT_ONLY", "models": [], "errors": []}
    train = test = weighted = None
    try:
        expected = 1438 if stage == "M2" else 14368
        actual = frame.count()
        if actual != expected or set(frame.columns) != set(["id", "group", "label"] + profile):
            raise ValueError(f"{stage}: changed dataset/schema; actual={actual}, expected={expected}")
        train_ids, test_ids, group_stats = stratified_account_split(frame, .8, seed)
        split_checks = validate_split(frame, train_ids, test_ids)
        if not split_checks["passed"]:
            raise ValueError(f"Invalid holdout: {split_checks}")
        train = frame.join(train_ids.select("id"), "id", "inner").cache()
        test = frame.join(test_ids.select("id"), "id", "inner").cache()
        train_n, test_n = train.count(), test.count()
        weighted, weights = add_class_weights(train)
        weighted = assign_cv_folds(weighted, num_folds=3, seed=seed).cache()
        fold_stats = [row.asDict() for row in weighted.groupBy("cv_fold", "label").count().orderBy("cv_fold", "label").collect()]
        result.update({"rows": actual, "train": train_n, "test": test_n,
                       "train_labels": labels(train), "test_labels": labels(test),
                       "class_weights": {str(k): v for k, v in weights.items()},
                       "groups": group_stats, "folds": fold_stats,
                       "split_checks": split_checks, "features": profile})
        print(f"\n{stage} DRAFT rows={actual} train={train_n} test={test_n} weights={weights}", flush=True)
        for model_name in ("LR", "DT", "RF"):
            cv_model = predictions = None
            print(f"{stage} {model_name}: START real 3-fold CV (2 candidates)", flush=True)
            try:
                cv = build_cross_validator(model_name, profile, seed=seed, num_folds=3,
                                           smoke=True, fold_col="cv_fold")
                started = perf_counter()
                cv_model = cv.fit(weighted)
                train_time = perf_counter() - started
                scores = [float(value) for value in cv_model.avgMetrics]
                if len(scores) != 2 or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                    raise ValueError(f"Invalid CV scores: {scores}")
                best_index = max(range(len(scores)), key=scores.__getitem__)
                best_pipeline = cv_model.bestModel
                stages = best_pipeline.stages
                has_scaler = any(isinstance(value, StandardScalerModel) for value in stages)
                if not isinstance(stages[0], ImputerModel) or not isinstance(stages[1], VectorAssembler):
                    raise AssertionError("Imputer and assembler are not fitted inside the pipeline")
                if has_scaler != (model_name == "LR"):
                    raise AssertionError("Only LR may use StandardScaler")
                if stages[0].getInputCols() != profile or stages[1].getInputCols() != stages[0].getOutputCols():
                    raise AssertionError("Assembler whitelist differs from the contract")
                predictions = best_pipeline.transform(test).cache()
                metrics = evaluate_binary(predictions)
                if metrics["n_test"] != test_n:
                    raise AssertionError("Prediction omitted holdout rows")
                row = {"feature_set": f"{stage}_A_DRAFT", "model": model_name,
                       "params": model_parameters(stages[-1]), **metrics,
                       "cv_f1_fake": scores[best_index], "cv_scores": scores,
                       "cv_grid": [{p.name: value for p, value in grid.items()} for grid in cv.getEstimatorParamMaps()],
                       "train_time_s": train_time, "status": "PASS"}
                image_path = run_dir / f"{stage}_{model_name}_confusion_DRAFT.png"
                plot_confusion_matrix(metrics, image_path, f"{stage} {model_name} — DRAFT, not official")
                row["confusion_image"] = str(image_path.relative_to(root))
                write_json(run_dir / f"{stage}_{model_name}.json", row)
                result["models"].append(row)
                print(f"{stage} {model_name}: PASS accuracy={metrics['accuracy']:.6f} "
                      f"precision_fake={metrics['precision_fake']:.6f} recall_fake={metrics['recall_fake']:.6f} "
                      f"f1_fake={metrics['f1_fake']:.6f} auc={metrics['auc']:.6f} "
                      f"CV_F1_fake={scores[best_index]:.6f} train_time_s={train_time:.2f}", flush=True)
            except Exception as exc:
                result["errors"].append(f"{model_name}: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                print(f"{stage} {model_name}: FAIL", flush=True)
            finally:
                if predictions is not None:
                    predictions.unpersist()
                cv_model = None
        if result["models"]:
            write_metrics_csv(result["models"], run_dir / f"{stage}_metrics_DRAFT.csv")
        result["status"] = "PASS" if len(result["models"]) == 3 and not result["errors"] else "FAIL"
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        for cached in (weighted, train, test, frame):
            if cached is not None:
                cached.unpersist()
    write_json(run_dir / f"{stage}_summary.json", result)
    print(f"{stage} MODEL EXECUTION: {result['status']}", flush=True)
    return result


def prepare_m4_split(spark: SparkSession, root: Path, seed: int = 42) -> dict:
    """Validate official features and persist one shared holdout; never fit M4."""
    profile, behavior = load_feature_columns(root)
    source = root / "data" / "M4"
    accounts = (spark.read.option("header", True).option("inferSchema", False)
                .option("mode", "FAILFAST").csv((source / "accounts_final.csv").as_uri())
                .withColumn("label", F.col("label").cast("double")).cache())
    a = read_parquet(spark, source / "features_A_final.parquet").cache()
    b = read_parquet(spark, source / "features_B_final.parquet").cache()
    try:
        expected_labels = {"0": 1083, "1": 9114}
        summaries = {}
        for name, frame, columns in (("accounts", accounts, []), ("A", a, profile), ("B", b, profile + behavior)):
            if set(frame.columns) != set(["id", "group", "label"] + columns):
                raise ValueError(f"M4 {name}: schema differs from contract")
            for column in columns:
                if frame.schema[column].dataType.simpleString() != "double":
                    raise ValueError(f"M4 {name}.{column}: expected double")
            expressions = [F.count("*").alias("rows"), F.countDistinct("id").alias("unique_ids"),
                           F.min(F.xxhash64(*frame.columns)).alias("full_scan")]
            expressions += [F.count(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1)).alias("missing_" + c)
                            for c in frame.columns]
            expressions += [F.count(F.when(F.isnan(c) | (F.abs(F.col(c)) == float("inf")), 1)).alias("nonfinite_" + c)
                            for c in columns]
            stats = frame.agg(*expressions).first().asDict()
            missing = {c: stats["missing_" + c] for c in frame.columns if stats["missing_" + c] and c != "std_tweet_len"}
            invalid_numeric = {c: stats["nonfinite_" + c] for c in columns if stats["nonfinite_" + c]}
            if stats["rows"] != 10197 or stats["unique_ids"] != 10197 or labels(frame) != expected_labels or missing or invalid_numeric:
                raise ValueError(f"M4 {name}: rows/IDs/labels/missing/finite checks failed: {stats}")
            summaries[name] = {"rows": stats["rows"], "unique_ids": stats["unique_ids"],
                               "labels": labels(frame), "features": len(columns),
                               "std_tweet_len_null": stats.get("missing_std_tweet_len", 0)}
        for name, frame in (("A", a), ("B", b)):
            joined = frame.alias("f").join(accounts.alias("k"), "id")
            conflict = joined.where(~F.col("f.group").eqNullSafe(F.col("k.group")) |
                                    ~F.col("f.label").cast("double").eqNullSafe(F.col("k.label"))).count()
            if conflict:
                raise ValueError(f"M4 {name}: label/group differ from official accounts")
        null_flag_errors = b.where(~F.col("std_tweet_len_missing").eqNullSafe(F.col("std_tweet_len").isNull().cast("double"))).count()
        if null_flag_errors:
            raise ValueError("M4 B: std_tweet_len_missing does not match nulls")
        ab = a.alias("a").join(b.alias("b"), "id")
        mismatches = ab.agg(*[F.count(F.when(~F.col(f"a.{c}").eqNullSafe(F.col(f"b.{c}")), 1)).alias(c) for c in profile]).first().asDict()
        if any(mismatches.values()):
            raise ValueError(f"M4 A/B profile values disagree: {mismatches}")
        # Match config.PROCESSED and guide 5.6; M4 sources remain in data/M4.
        train_path, test_path = (root / "data" / "processed" / name for name in ("train_ids.csv", "test_ids.csv"))
        manifest_path = train_path.parent / "split_manifest.json"
        source_digest = fingerprint(source / "accounts_final.csv")
        if train_path.exists() != test_path.exists():
            raise FileExistsError("Only one saved split exists; refusing to silently recreate the other")
        if train_path.exists():
            if not manifest_path.is_file():
                raise ValueError("Saved IDs have no split_manifest.json; cannot certify the seed/source without review")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["seed"] != seed or manifest["accounts_sha256"] != source_digest:
                raise ValueError("Saved split belongs to another seed/source; preserved without overwriting")
            if manifest["train_sha256"] != fingerprint(train_path) or manifest["test_sha256"] != fingerprint(test_path):
                raise ValueError("Saved split checksum differs from its manifest")
            train_ids, test_ids = load_id_csv(spark, train_path), load_id_csv(spark, test_path)
            reused = True
        else:
            train_ids, test_ids, _ = stratified_account_split(accounts, .8, seed)
            validate_split(accounts, train_ids, test_ids, a, b)
            write_id_csv(train_ids, train_path)
            write_id_csv(test_ids, test_path)
            manifest = {"seed": seed, "method": "guide_5.6_sklearn_group_stratified_80_20_stable_id_order",
                        "source": str(source / "accounts_final.csv"), "accounts_sha256": source_digest,
                        "train_sha256": fingerprint(train_path), "test_sha256": fingerprint(test_path)}
            write_json(manifest_path, manifest)
            # Verify the files that notebook 04 will actually read, not only in-memory keys.
            train_ids, test_ids = load_id_csv(spark, train_path), load_id_csv(spark, test_path)
            reused = False
        checks = validate_split(accounts, train_ids, test_ids, a, b)
        if checks["train"] != 8157 or checks["test"] != 2040:
            raise ValueError(f"Unexpected 80/20 sizes for 10,197 accounts: {checks}")
        # Prepare all factories for A and B without fitting a classifier on M4.
        for columns in (profile, profile + behavior):
            for model in ("LR", "DT", "RF"):
                build_pipeline(model, columns, seed=seed, smoke=False)
        result = {"status": "PASS", "scope": "SPLIT_ONLY_NO_M4_TRAINING", **checks,
                  "datasets": summaries, "std_flag_mismatches": null_flag_errors,
                  "train_path": str(train_path.relative_to(root)), "test_path": str(test_path.relative_to(root)),
                  "manifest": str(manifest_path.relative_to(root)), "reused_existing_ids": reused,
                  "seed": seed, "errors": []}
        print(f"\nM4 SPLIT: PASS train={checks['train']} test={checks['test']} overlap={checks['overlap']} missing={checks['missing']} extra={checks['extra']}", flush=True)
        for row in checks["groups"]:
            print(f"  GROUP {row}", flush=True)
        return result
    finally:
        for frame in (accounts, a, b):
            frame.unpersist()


def write_run_report(root: Path, run_dir: Path, results: dict) -> Path:
    lines = ["# TV2 — chạy thử M2/M3 và chuẩn bị split M4", "",
             "**TẤT CẢ metric/hình bên dưới là CHẠY THỬ, không phải kết quả chính thức.**", "",
             f"Run: `{run_dir.name}`. Môi trường: `{results.get('runtime', 'chưa khởi tạo')}`.", "",
             "## Repository và tài liệu", "",
             "Thư mục hiện tại không có `.git`; không có remote/commit để xác minh. URL ghi trong "
             "`Cach_chia_GitHub_Drive_Project19_final.docx`: `https://github.com/ptathuw231/fake-account-detection.git`. "
             "Xem hướng dẫn clone riêng trong `reports/huong_dan_clone_va_chay_TV2.md`; không clone đè hoặc khởi tạo Git giả trong thư mục ZIP.", "",
             "Đã đọc hợp đồng, config, báo cáo bàn giao, notebook/script hiện có và "
             "`C:/Users/HP/Downloads/Huong_dan_Project_DeTai19_FakeAccount_v15.docx` mục 5.6–5.8.", "",
             "- Seed 42; holdout 80/20 phân tầng theo group, group<10 gộp theo nhãn, theo mục 5.6. "
             "Sắp khóa theo id trước khi chia để không phụ thuộc thứ tự phân vùng Parquet.",
             "- Class weight N_train/(2*n_class) tính một lần từ outer train, dùng chung các fold theo hướng dẫn; không lấy dữ liệu test.",
             "- Imputer median nằm trong Pipeline; StandardScaler chỉ LR. Hai bước được fit lại trong CV từng fold.",
             "- CV 3-fold trên TRAIN, chọn tham số theo **F1_fake**, không theo weighted F1 hoặc test. Fold được gán xác định theo group bằng hash(seed,id).",
             "- Grid chạy thử: LR regParam=[0.01,0.1], maxIter=40; DT maxDepth=[3,5]; RF numTrees=[5,10], maxDepth=5. "
             "Đây là grid nhỏ thử code; factories có grid chính thức nhưng chưa chạy trên M4.",
             "- Không đưa id/group/label, trọng số hoặc cv_fold vào vector. Đánh giá holdout không dùng trọng số.", "",
             "## Kết quả chạy mô hình thực tế", "",
             "| Mốc | Trạng thái | Dòng | Train | Test |", "|---|---|---:|---:|---:|"]
    for stage in ("M2", "M3"):
        value = results.get(stage, {})
        lines.append(f"| {stage} | {value.get('status', 'FAIL/CHƯA CHẠY')} | {value.get('rows', '—')} | {value.get('train', '—')} | {value.get('test', '—')} |")
    lines += ["", "M2/M3 chỉ PASS nếu cả LR, DT và RF đã fit CV 3-fold và dự đoán/đánh giá holdout thành công; không dựa trên schema.", "",
              "| Mốc | Model | Accuracy | Precision_fake | Recall_fake | F1_fake | AUC | CV F1_fake | Thời gian CV + refit (s) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in ("M2", "M3"):
        for row in results.get(stage, {}).get("models", []):
            values = " | ".join(f"{row[name]:.6f}" for name in ("accuracy", "precision_fake", "recall_fake", "f1_fake", "auc", "cv_f1_fake"))
            lines.append(f"| {stage} | {row['model']} | {values} | {row['train_time_s']:.2f} |")
    for stage in ("M2", "M3"):
        value = results.get(stage, {})
        lines += ["", f"### {stage}: chi tiết chạy thử", "",
                  f"Phân bố TRAIN: `{value.get('train_labels', {})}`; TEST: `{value.get('test_labels', {})}`; "
                  f"class weight từ TRAIN: `{value.get('class_weights', {})}`.", "",
                  f"Fold counts: `{value.get('folds', [])}`."]
        for row in value.get("models", []):
            lines += ["", f"{row['model']}: params=`{row['params']}`; grid=`{row['cv_grid']}`; "
                      f"avg F1 theo grid=`{row['cv_scores']}`; confusion=[[TN={row['tn']}, FP={row['fp']}], [FN={row['fn']}, TP={row['tp']}]].", "",
                      f"![{stage} {row['model']} DRAFT]({Path(row['confusion_image']).name})"]
        lines.extend(f"- FAIL: {message}" for message in value.get("errors", []))
    lines += ["", "**M3 chưa lọc theo tweet, chỉ chạy nháp. Không ghi bất kỳ metric M2/M3 nào vào bảng kết quả chính thức.**", "",
              "## M4: Train/Test dùng chung A/B", ""]
    m4 = results.get("M4", {})
    lines += [f"Trạng thái: **{m4.get('status', 'FAIL/CHƯA CHẠY')}**. "
              f"Train={m4.get('train', '—')}; Test={m4.get('test', '—')}; tổng={m4.get('total', '—')}; "
              f"giao={m4.get('overlap', '—')}; mất={m4.get('missing', '—')}; thừa={m4.get('extra', '—')}.", "",
              f"Đường dẫn chuẩn theo config: `{m4.get('train_path', 'chưa tạo')}`, `{m4.get('test_path', 'chưa tạo')}`; "
              f"manifest `{m4.get('manifest', 'chưa tạo')}`. Notebook04 phải đọc lại cặp này, không chia lại.", "",
              "| Group | Tổng | Train | Test |", "|---|---:|---:|---:|"]
    for row in m4.get("groups", []):
        lines.append(f"| {row['group']} | {row['total']} | {row['train']} | {row['test']} |")
    lines += ["", f"Xác minh A/B dùng chung ID: `{m4.get('feature_sets', {})}`.", "",
              f"Kiểm tra lại M4: `{m4.get('datasets', {})}`; cờ std lệch=`{m4.get('std_flag_mismatches', 'chưa kiểm tra')}`.", "",
              "B có null hợp lệ ở std_tweet_len; pipeline median Imputer xử lý từ TRAIN, giữ cờ thiếu. "
              "Không fit Imputer/Scaler/classifier trên M4 trong lần chạy này."]
    lines.extend(f"- FAIL: {message}" for message in m4.get("errors", []))
    lines += ["", "## Toàn vẹn, lỗi và điều kiện bước tiếp theo", "",
              f"SHA-256 các file dữ liệu/code TV1 đã tồn tại trước chạy: `{results.get('integrity', {})}`.", "",
              "`.gitignore` hiện có data/, results/, models/, *.csv, *.parquet. Không đẩy dữ liệu/kết quả/mô hình lên GitHub.", "",
              "Windows có thể in WARN thiếu winutils/native Hadoop và Access denied khi PySpark dọn tiến trình lúc thoát. "
              "Trạng thái PASS chỉ được ghi khi fit, CV và đánh giá đã hoàn tất; lỗi thực thi được ghi rõ thay vì tạo metric giả."]
    lines.extend(f"- Lỗi môi trường/thực thi: {message}" for message in results.get("errors", []))
    ready = (all(results.get(key, {}).get("status") == "PASS" for key in ("M2", "M3", "M4"))
             and results.get("integrity", {}).get("passed", False) and not results.get("errors"))
    lines += ["", f"**Sẵn sàng về code/dữ liệu để triển khai notebook04: {'CÓ' if ready else 'CHƯA'}**. "
              "Cần clone đúng repo trước khi commit/đối chiếu phiên bản code. Chưa chạy 6 thí nghiệm M4 chính thức, chưa tạo notebook04 hoặc bảng kết quả chính thức.", ""]
    path = run_dir / "bao_cao_chay_thu_TV2.md"
    with path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path


def run_workflow(root: Path = ROOT, java_home: Path | None = None) -> dict:
    """CLI/notebook entry point; all outputs are real and each run is isolated."""
    import config
    before = protected_snapshot(root)
    run_dir = new_run_directory(root)
    results = {"run_dir": str(run_dir), "errors": [], "seed": config.SEED}
    spark = None
    try:
        spark = create_training_spark(root, java_home)
        results["runtime"] = f"Python {sys.version.split()[0]}; Spark {spark.version}; Java " + spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
        for stage in ("M2", "M3"):
            results[stage] = run_draft_stage(spark, root, stage, run_dir, config.SEED)
        try:
            results["M4"] = prepare_m4_split(spark, root, config.SEED)
        except Exception as exc:
            traceback.print_exc()
            results["M4"] = {"status": "FAIL", "errors": [f"{type(exc).__name__}: {exc}"]}
    except Exception as exc:
        traceback.print_exc()
        results["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception as exc:
                results["errors"].append(f"Spark stop: {exc}")
        changed = [str(path) for path, digest in before.items() if not path.is_file() or fingerprint(path) != digest]
        results["integrity"] = {"passed": not changed, "files_checked": len(before), "changed": changed}
        report = write_run_report(root, run_dir, results)
        results["report"] = str(report)
        write_json(run_dir / "run_summary.json", results)
        print("\n========== TV2 FINAL SUMMARY ==========", flush=True)
        for stage in ("M2", "M3", "M4"):
            print(stage, results.get(stage, {}).get("status", "FAIL/NOT_RUN"), flush=True)
        print("M4 TRAIN/TEST:", results.get("M4", {}).get("train"), results.get("M4", {}).get("test"), flush=True)
        print("INTEGRITY:", results["integrity"], flush=True)
        print("REPORT:", report, flush=True)
    return results


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java-home", type=Path)
    args = parser.parse_args()
    result = run_workflow(ROOT, args.java_home)
    passed = all(result.get(stage, {}).get("status") == "PASS" for stage in ("M2", "M3", "M4")) and result["integrity"]["passed"] and not result["errors"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
