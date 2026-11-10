"""M5 inference with the already selected M4 RF_B PipelineModel; never fit.

This module validates tabular feature inputs before starting Spark. Predictions
use all 20 approved features and the saved median Imputer, assembler and forest.
The two probability outputs are uncalibrated forest votes, not certainty scores.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
from typing import BinaryIO, TextIO

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_RUN_ID = "20261109_111834_1dc92972"
MODEL_NAME = "RF_B"
MAX_BATCH_ROWS = 10_000
FEATURE_COLS = (
    "statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count",
    "follower_friend_ratio", "has_description", "description_len", "has_url",
    "screen_name_len", "digits_in_name", "default_profile_image",
    "avg_tweet_len", "std_tweet_len", "retweet_ratio", "url_ratio",
    "hashtag_ratio", "mention_ratio", "duplicate_ratio", "std_tweet_len_missing",
)
METADATA_COLS = ("id", "group", "label")
EXPECTED_PLAN_DIGEST = "9a169e0eaed25b2d25a4e0b34bb16ff1f1bc5a03c8fa5810217e62d33153e709"
LOCKED_FILES = {
    "plan.json": "9b0c348976593799fc6081ec05ccae166bf424e7eda2d93e4ec952fa415e6653",
    "selection_complete.json": "d8b4fce3a0780069f7093b9009b0fb2ed694c5eee4b3576fd80fddd49cc7ef27",
    "primary_model_locked.json": "a8b46548356b30882692d1f0263a2363f4bbefc6b17ab5249919d5bcc9efb3f4",
    "provenance.json": "3aebce7d13eefd2124968132b055c9f0434ec4edc843072ec42b473965be53a6",
}
_CACHE: dict[Path, "RFAccountPredictor"] = {}
_CACHE_LOCK = threading.RLock()


def _csv_text(source: Path | str | bytes | bytearray | BinaryIO | TextIO) -> str:
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif hasattr(source, "read"):
        position = None
        try:
            position = source.tell()
            source.seek(0)
        except (AttributeError, OSError, io.UnsupportedOperation):
            pass
        try:
            raw = source.read()
        finally:
            if position is not None:
                try:
                    source.seek(position)
                except (AttributeError, OSError, io.UnsupportedOperation):
                    pass
    else:
        raise TypeError("CSV phải là đường dẫn, bytes hoặc file đã mở.")
    if isinstance(raw, str):
        return raw.removeprefix("\ufeff")
    if not isinstance(raw, bytes):
        raise TypeError("File CSV phải trả về bytes hoặc chuỗi UTF-8.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV phải dùng mã hóa UTF-8 (có thể có BOM).") from exc


def read_feature_csv(source: Path | str | bytes | bytearray | BinaryIO | TextIO) -> pd.DataFrame:
    """Read UTF-8 CSV without numeric ID conversion or duplicate-header mangling.

    Metadata strings, including leading zeroes and literal ``NA`` IDs, remain
    intact. Numeric parsing and missing values are handled by validate_features.
    """
    text = _csv_text(source)
    if not text.strip():
        raise ValueError("CSV trống, chưa có dữ liệu đầu vào.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader)
    except (StopIteration, csv.Error) as exc:
        raise ValueError("Không đọc được dòng tiêu đề CSV.") from exc
    if len(header) != len(set(header)):
        duplicates = sorted({name for name in header if header.count(name) > 1})
        raise ValueError(f"CSV có tên cột trùng: {duplicates}.")
    if not header or any(not name for name in header):
        raise ValueError("CSV có tên cột rỗng; cần tiêu đề đúng hợp đồng dữ liệu.")
    try:
        row_count = 0
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            row_count += 1
            if len(row) != len(header):
                raise ValueError(
                    f"Dòng dữ liệu {row_count} có {len(row)} trường, cần đúng {len(header)} trường theo tiêu đề."
                )
            if row_count > MAX_BATCH_ROWS:
                raise ValueError(f"Mỗi lần dự đoán tối đa {MAX_BATCH_ROWS:,} dòng.")
    except csv.Error as exc:
        raise ValueError(f"Cấu trúc CSV không hợp lệ: {exc}") from exc
    try:
        frame = pd.read_csv(
            io.StringIO(text), dtype=str, keep_default_na=False,
            nrows=MAX_BATCH_ROWS + 1, on_bad_lines="error", index_col=False,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise ValueError(f"CSV không hợp lệ: {exc}") from exc
    if list(frame.columns) != header:
        raise ValueError("Tiêu đề CSV không được tự đổi tên hoặc thêm cột chỉ mục.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Mỗi lần dự đoán tối đa {MAX_BATCH_ROWS:,} dòng.")
    if frame.empty:
        raise ValueError("CSV chỉ có tiêu đề, chưa có tài khoản cần dự đoán.")
    return frame


def _blank_to_missing(value):
    if isinstance(value, str) and (not value.strip() or value.strip().casefold() == "nan"):
        return None
    return value


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return numeric contract features in saved order, preserving optional metadata.

    Missing numeric values are passed to the *saved* median Imputer. The missing
    flag must be finite 0/1 and agree with std_tweet_len. A wholly blank feature
    row is rejected. No feature values are learned, filled or clipped here.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Đầu vào phải là pandas.DataFrame.")
    if frame.columns.has_duplicates:
        raise ValueError("Đầu vào có tên cột trùng.")
    if frame.empty:
        raise ValueError("Đầu vào trống, chưa có tài khoản cần dự đoán.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Mỗi lần dự đoán tối đa {MAX_BATCH_ROWS:,} dòng.")
    missing = [column for column in FEATURE_COLS if column not in frame.columns]
    extra = [str(column) for column in frame.columns if column not in FEATURE_COLS + METADATA_COLS]
    if missing:
        raise ValueError(f"Thiếu đặc trưng bắt buộc: {', '.join(missing)}.")
    if extra:
        raise ValueError(
            f"Cột không được hỗ trợ: {', '.join(extra)}. "
            "Chỉ nhận 20 đặc trưng và metadata tùy chọn id, group, label; "
            "không nhận cột nội bộ, cv_fold hoặc class_weight."
        )
    result = pd.DataFrame(index=frame.index)
    for column in FEATURE_COLS:
        values = frame[column].map(_blank_to_missing)
        try:
            numeric = pd.to_numeric(values, errors="raise").astype("float64")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Cột {column} chứa giá trị không phải số hợp lệ.") from exc
        infinite = np.isinf(numeric.to_numpy())
        if infinite.any():
            rows = (np.flatnonzero(infinite)[:5] + 1).tolist()
            raise ValueError(f"Cột {column} có Infinity tại dòng {rows}; chỉ nhận số hữu hạn hoặc thiếu.")
        result[column] = numeric
    observed = result[list(FEATURE_COLS[:-1])].notna().any(axis=1)
    if not observed.all():
        rows = (np.flatnonzero(~observed.to_numpy())[:5] + 1).tolist()
        raise ValueError(f"Dòng {rows} chưa có giá trị đặc trưng quan sát được; hãy nhập dữ liệu.")
    flag = result["std_tweet_len_missing"]
    if not flag.isin([0.0, 1.0]).all():
        raise ValueError("std_tweet_len_missing phải là 0 hoặc 1, không được thiếu.")
    actual_missing = result["std_tweet_len"].isna().astype("float64")
    if not flag.eq(actual_missing).all():
        rows = (np.flatnonzero(~flag.eq(actual_missing).to_numpy())[:5] + 1).tolist()
        raise ValueError(f"std_tweet_len_missing không khớp std_tweet_len tại dòng {rows}.")
    for column in METADATA_COLS:
        if column in frame.columns:
            result[column] = frame[column].copy()
    return result.reset_index(drop=True)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise RuntimeError(f"Đường dẫn artifact nằm ngoài repository: {relative}")
    return path


def _model_files(path: Path) -> dict[str, str]:
    return {file.relative_to(path).as_posix(): _sha(file)
            for file in sorted(path.rglob("*")) if file.is_file()}


def _locked_artifacts(root: Path):
    """Verify pinned original metadata and every native saved RF_B model file."""
    directory = root / "results" / "M4" / MODEL_RUN_ID
    frozen: dict[Path, str] = {}
    for name, expected in LOCKED_FILES.items():
        path = directory / name
        if not path.is_file() or _sha(path) != expected:
            raise RuntimeError(f"Artifact mô hình đã thay đổi hoặc bị thiếu: {path}")
        frozen[path] = expected
    plan = _json(directory / "plan.json")
    marker = _json(directory / "selection_complete.json")
    primary = _json(directory / "primary_model_locked.json")
    provenance = _json(directory / "provenance.json")
    body = {key: value for key, value in plan.items() if key not in ("digest", "json", "cv_estimators")}
    digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()
    names = {f"{model}_{feature_set}" for feature_set in ("A", "B") for model in ("LR", "DT", "RF")}
    if (digest != EXPECTED_PLAN_DIGEST or plan.get("digest") != digest
            or marker.get("plan_digest") != digest or primary.get("plan_digest") != digest
            or marker.get("status") != "SELECTED_ALL_6"
            or set(marker.get("experiments", {})) != names
            or marker.get("run_id") != MODEL_RUN_ID
            or primary.get("name") != MODEL_NAME or primary.get("model") != "RF"
            or primary.get("feature_set") != "B" or primary.get("status") != "LOCKED_BEFORE_TEST"
            or primary.get("selection_scope") != "TRAIN_CV_ONLY"
            or primary.get("selection_sha256") != LOCKED_FILES["selection_complete.json"]):
        raise RuntimeError("Plan/selection/primary model không khớp run RF_B đã khóa.")
    record = marker["experiments"][MODEL_NAME]
    model_path = root / "models" / "M4" / MODEL_RUN_ID / MODEL_NAME
    params = record["params"]
    # Training metadata retains the author's historical absolute model_path.
    # Never follow it: handover copies use the same pinned native artifacts at
    # this fixed repository-relative location on the recipient's machine.
    if (record.get("feature_cols") != list(FEATURE_COLS)
            or primary.get("params") != params
            or params.get("numTrees") != 50 or params.get("maxDepth") != 10
            or params.get("seed") != 42 or params.get("weightCol") != "class_weight"
            or record["persistence"].get("status") != "PASS"):
        raise RuntimeError("RF_B phải có đúng 20 đặc trưng, 50 cây, depth=10, seed=42 và persistence PASS.")
    inventory = record["persistence"]["files_sha256"]
    if not inventory or _model_files(model_path) != inventory:
        raise RuntimeError("SHA-256 hoặc danh sách file mô hình RF_B không khớp bản đã lưu.")
    for relative, expected in provenance["source_sha256"].items():
        path = _inside(root, relative)
        if not path.is_file() or _sha(path) != expected:
            raise RuntimeError(f"Nguồn/split/code chính thức đã thay đổi: {relative}")
        frozen[path] = expected
    return model_path, inventory, frozen


def _runtime(spark, root: Path) -> None:
    expected_python = (root / ".venv" / "Scripts" / "python.exe").resolve()
    java = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
    if (Path(sys.executable).resolve() != expected_python or sys.version_info[:2] != (3, 11)
            or spark.version != "3.5.3" or not java.startswith("17.")):
        raise RuntimeError(
            f"Cần .venv Python 3.11, Spark 3.5.3, Java 17 của {root}; "
            f"hiện tại {sys.executable}, Spark {spark.version}, Java {java}."
        )


def _configured_home(name: str, default: Path, required: tuple[str, ...]) -> Path:
    """Honor an explicit environment choice; fail clearly rather than replace it."""
    configured = os.environ.get(name, "").strip().strip('"')
    directory = Path(configured) if configured else default
    if name == "JAVA_HOME" and directory.name.casefold() in {"java.exe", "java"}:
        if directory.parent.name.casefold() != "bin":
            raise RuntimeError("JAVA_HOME phải trỏ tới thư mục JDK chứa bin/java.exe, không phải file Java tùy ý.")
        directory = directory.parent.parent
    directory = directory.expanduser().resolve()
    missing = [relative for relative in required if not (directory / relative).is_file()]
    if not directory.is_dir() or missing:
        origin = f"biến môi trường {name}" if configured else f"mặc định {name}"
        raise RuntimeError(
            f"{origin} không hợp lệ: {directory}; thiếu {', '.join(missing) or 'thư mục gốc'}. "
            f"Đặt {name} thành thư mục gốc cài đặt hợp lệ trước khi chạy demo."
        )
    return directory


def _create_spark(root: Path):
    """Own a new Spark session when none exists; never stop somebody else's."""
    if Path(sys.executable).resolve() != (root / ".venv" / "Scripts" / "python.exe").resolve():
        raise RuntimeError("Hãy chạy bằng .venv của repository chính thức.")
    java_home = _configured_home("JAVA_HOME", Path("E:/"), ("bin/java.exe",))
    hadoop_home = _configured_home("HADOOP_HOME", Path("C:/hadoop"), ("bin/winutils.exe", "bin/hadoop.dll"))
    os.environ["JAVA_HOME"] = str(java_home)
    os.environ["HADOOP_HOME"] = str(hadoop_home)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    prefix = [str(hadoop_home / "bin"), str(java_home / "bin")]
    previous = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(prefix + [part for part in previous if part.casefold() not in {p.casefold() for p in prefix}])
    from pyspark.sql import SparkSession
    existing = SparkSession.getActiveSession() or SparkSession._instantiatedSession
    if existing is not None and getattr(existing.sparkContext, "_jsc", None) is not None:
        _runtime(existing, root)
        return existing, False
    temporary = root / "spark_tmp"
    temporary.mkdir(exist_ok=True)
    spark = (SparkSession.builder.master("local[2]").appName("M5_SAVED_RF_B_INFERENCE_ONLY")
             .config("spark.driver.memory", "2g").config("spark.local.dir", str(temporary))
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", "4").config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
    try:
        _runtime(spark, root)
        spark.sparkContext.setLogLevel("ERROR")
    except Exception:
        spark.stop()
        raise
    return spark, True


def _validate_saved_pipeline(model) -> None:
    from pyspark.ml.classification import RandomForestClassificationModel
    from pyspark.ml.feature import ImputerModel, VectorAssembler
    stages = model.stages
    outputs = [f"__tv2_imputed_{column}" for column in FEATURE_COLS]
    if len(stages) != 3 or not isinstance(stages[0], ImputerModel) or not isinstance(stages[1], VectorAssembler) or not isinstance(stages[2], RandomForestClassificationModel):
        raise RuntimeError("RF_B đã lưu phải gồm ImputerModel, VectorAssembler và RandomForestClassificationModel.")
    imputer, assembler, forest = stages
    if (imputer.getStrategy() != "median" or imputer.getInputCols() != list(FEATURE_COLS)
            or imputer.getOutputCols() != outputs or not math.isnan(imputer.getMissingValue())
            or assembler.getInputCols() != outputs or assembler.getOutputCol() != "__tv2_features"
            or assembler.getHandleInvalid() != "error" or forest.getFeaturesCol() != "__tv2_features"
            or forest.getLabelCol() != "label" or forest.getWeightCol() != "class_weight"
            or forest.getNumTrees != 50 or forest.getMaxDepth() != 10 or forest.getSeed() != 42
            or forest.numFeatures != 20 or forest.numClasses != 2):
        raise RuntimeError("Pipeline RF_B không còn khớp ngữ nghĩa/đặc trưng/siêu tham số chính thức.")


class RFAccountPredictor:
    """Loaded read-only predictor. Repeated predict calls reuse its saved model.

    .close() stops Spark only when this object created the session. Call
    load_predictor again after closing to obtain a fresh live predictor.
    """

    features = FEATURE_COLS
    model_run_id = MODEL_RUN_ID

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._lock = threading.RLock()
        self._closed = False
        self._spark = None
        self._owns_spark = False
        self._model_path, self._inventory, self._frozen = _locked_artifacts(self.root)
        try:
            self._spark, self._owns_spark = _create_spark(self.root)
            from pyspark.ml import PipelineModel
            self._model = PipelineModel.load(self._model_path.as_uri())
            _validate_saved_pipeline(self._model)
            self._assert_frozen()
        except Exception:
            if self._spark is not None and self._owns_spark:
                self._spark.stop()
            self._closed = True
            raise

    def _assert_frozen(self) -> None:
        if self._closed or self._spark is None:
            raise RuntimeError("Predictor đã đóng; gọi load_predictor() để tải lại.")
        _runtime(self._spark, self.root)
        changed = [str(path) for path, digest in self._frozen.items()
                   if not path.is_file() or _sha(path) != digest]
        if changed or _model_files(self._model_path) != self._inventory:
            raise RuntimeError(f"Artifact/nguồn chính thức thay đổi; dừng dự đoán. {changed[:3]}")

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        normalized = validate_features(frame)
        with self._lock:
            self._assert_frozen()
            from pyspark.ml.functions import vector_to_array
            from pyspark.sql.types import DoubleType, LongType, StructField, StructType
            schema = StructType([StructField("row_index", LongType(), False)] + [
                StructField(column, DoubleType(), True) for column in FEATURE_COLS
            ])
            records = [tuple([index] + [None if pd.isna(value) else float(value) for value in values])
                       for index, values in enumerate(normalized[list(FEATURE_COLS)].itertuples(index=False, name=None), 1)]
            features = self._spark.createDataFrame(records, schema=schema)
            rows = (self._model.transform(features)
                    .select("row_index", "prediction", vector_to_array("probability").alias("probability"))
                    .orderBy("row_index").collect())
            if len(rows) != len(normalized) or [row.row_index for row in rows] != list(range(1, len(normalized) + 1)):
                raise RuntimeError("Số dòng hoặc thứ tự dự đoán không khớp đầu vào.")
            results = []
            for row in rows:
                prediction, probability = row.prediction, row.probability
                if (prediction not in (0.0, 1.0) or probability is None or len(probability) != 2
                        or any(not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in probability)
                        or not math.isclose(sum(probability), 1.0, rel_tol=0.0, abs_tol=1e-9)):
                    raise RuntimeError("Mô hình trả về nhãn hoặc xác suất không hợp lệ.")
                result = {"row_index": int(row.row_index)}
                if "id" in normalized.columns:
                    value = normalized.iloc[row.row_index - 1]["id"]
                    result["id"] = None if pd.isna(value) else str(value)
                result.update({"prediction": int(prediction),
                               "result_vi": "Tài khoản giả" if prediction == 1 else "Tài khoản thật",
                               "probability_real": float(probability[0]),
                               "probability_fake": float(probability[1]),
                               "model_run_id": MODEL_RUN_ID})
                results.append(result)
            self._assert_frozen()
            return pd.DataFrame(results)

    def close(self) -> None:
        with _CACHE_LOCK:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                if _CACHE.get(self.root) is self:
                    _CACHE.pop(self.root)
                try:
                    if self._owns_spark and self._spark is not None:
                        self._spark.stop()
                finally:
                    self._spark = None
                    self._model = None


def load_predictor(root: Path = ROOT) -> RFAccountPredictor:
    """Cache one live saved-model predictor per repository; no fit or training."""
    root = Path(root).resolve()
    with _CACHE_LOCK:
        predictor = _CACHE.get(root)
        if predictor is None or predictor._closed:
            predictor = RFAccountPredictor(root)
            _CACHE[root] = predictor
        return predictor
