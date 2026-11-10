#!/usr/bin/env python
r"""Prepare and verify TV1's M2/M3/M4 handoffs; never train or rewrite data.

PowerShell:
  .\.venv\Scripts\python.exe scripts\verify_m2_m3_m4.py --java-home E:\

The contract supplies the feature lists. Extra semantic diagnostics are warnings,
not new acceptance thresholds. Only the B assembler smoke test fills the allowed
std_tweet_len nulls, in memory, while retaining std_tweet_len_missing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import traceback
import zipfile

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import NumericType


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["id", "group", "label"]
HANDOFFS = {
    "M2": ["features_A_sample.parquet.zip"],
    "M3": ["features_A_v1.parquet.zip"],
    "M4": ["accounts_final.csv", "features_A_final.parquet.zip", "features_B_final.parquet.zip"],
}
ROWS = {"M2": 1438, "M3": 14368, "M4": 10197}
LABELS = {"M2": {"0": 375, "1": 1063}, "M4": {"0": 1083, "1": 9114}}
GROUPS = ["genuine_accounts", "fake_followers", "social_spambots_1",
          "social_spambots_2", "social_spambots_3", "traditional_spambots_1",
          "traditional_spambots_2", "traditional_spambots_3", "traditional_spambots_4"]
FORBIDDEN = set(KEYS + ["test_set_1", "test_set_2", "crawled_at", "timestamp",
                      "updated", "name", "screen_name", "description", "url", "n_tweets",
                      "account_age_days", "tweets_per_day"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contract_columns(text: str, prefix: str) -> list[str]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(prefix + " (") and line.endswith(":"))
    result = []
    for line in lines[start + 1:]:
        value = line.strip()
        if not re.fullmatch(r"[a-z][a-z0-9_]*(?:,\s*[a-z][a-z0-9_]*)*,?", value):
            break
        result.extend(part.strip() for part in value.split(",") if part.strip())
    if not result or len(result) != len(set(result)):
        raise ValueError(f"Cannot parse unique {prefix} from the data contract")
    return result


def check(state: dict, name: str, passed: bool, detail: str) -> None:
    state["checks"].append((name, bool(passed), detail))
    print(f"  {'PASS' if passed else 'FAIL'} {name}: {detail}", flush=True)


def sources_in(downloads: Path) -> dict[str, list[Path]]:
    wanted = {name for names in HANDOFFS.values() for name in names}
    found = {name: [] for name in wanted}
    for name in wanted:
        path = downloads / name
        if path.is_file():
            found[name].append(path.resolve())
    for directory, subdirs, files in os.walk(ROOT):
        subdirs[:] = [name for name in subdirs if name not in
                      {".venv", ".git", "spark_tmp", ".agents", ".codex"}]
        for name in wanted.intersection(files):
            path = (Path(directory) / name).resolve()
            if path not in found[name]:
                found[name].append(path)
    return found


def copy_exact(source: Path, destination: Path, data: bytes | None = None) -> None:
    expected = hashlib.sha256(data).hexdigest() if data is not None else sha256(source)
    if destination.exists():
        if not destination.is_file() or sha256(destination) != expected:
            raise ValueError(f"Destination differs; refusing to overwrite: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as target:
        if data is None:
            with source.open("rb") as original:
                shutil.copyfileobj(original, target)
        else:
            target.write(data)
    if sha256(destination) != expected:
        raise ValueError(f"Copy hash mismatch: {destination}")


def prepare(source: Path, milestone: str) -> tuple[Path, list[Path]]:
    parent = ROOT / "data" / milestone
    parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() != ".zip":
        destination = parent / source.name
        copy_exact(source, destination)
        return destination, [destination]
    expected_root = source.name.removesuffix(".zip")
    plan = []
    seen = set()
    with zipfile.ZipFile(source) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"ZIP CRC failure: {bad_member}")
        for entry in archive.infolist():
            relative = PurePosixPath(entry.filename)
            if (relative.is_absolute() or ".." in relative.parts or "\\" in entry.filename
                    or not relative.parts or relative.parts[0] != expected_root
                    or expected_root in relative.parts[1:]):
                raise ValueError(f"Unsafe/unexpected/nested archive path: {entry.filename}")
            target = parent.joinpath(*relative.parts)
            target.resolve().relative_to(parent.resolve())
            if str(target).casefold() in seen:
                raise ValueError(f"Duplicate ZIP member: {entry.filename}")
            seen.add(str(target).casefold())
            if entry.is_dir():
                if target.exists() and not target.is_dir():
                    raise ValueError(f"Not a directory: {target}")
                continue
            data = archive.read(entry)
            if target.exists() and (not target.is_file() or sha256(target) != hashlib.sha256(data).hexdigest()):
                raise ValueError(f"Destination differs; refusing to overwrite: {target}")
            plan.append((target, data))
        for target, data in plan:
            copy_exact(source, target, data)
    destination = parent / expected_root
    actual = {p.resolve() for p in destination.rglob("*") if p.is_file()}
    if actual != {p.resolve() for p, _ in plan}:
        raise ValueError(f"Unexpected files in prepared directory: {destination}")
    return destination, [target for target, _ in plan]


def blank(column):
    return column.isNull() | (F.trim(column.cast("string")) == "")


def count_when(expression, alias):
    return F.count(F.when(expression, 1)).alias(alias)


def load_frame(spark: SparkSession, path: Path) -> tuple[DataFrame, int]:
    if path.suffix.lower() == ".csv":
        return (spark.read.option("header", True).option("inferSchema", False)
                .option("mode", "FAILFAST").csv(path.as_uri())), 1
    files = sorted(p for p in path.glob("*.parquet") if p.is_file())
    if not files or (path / path.name).exists():
        raise ValueError(f"Missing Parquet files or doubly nested directory: {path}")
    if any(p.parent != path for p in path.rglob("*.parquet")):
        raise ValueError(f"Unexpected nested Parquet file: {path}")
    for item in files:
        with item.open("rb") as handle:
            start = handle.read(4)
            handle.seek(-4, os.SEEK_END)
            end = handle.read(4)
        if start != b"PAR1" or end != b"PAR1":
            raise ValueError(f"Invalid Parquet header/footer: {item}")
    # Python enumeration avoids NativeIO Windows directory-listing dependencies.
    return spark.read.option("mergeSchema", True).parquet(*[p.as_uri() for p in files]), len(files)


def describe(frame: DataFrame, features: list[str]) -> dict:
    metrics = [F.count("*").alias("rows"), F.min(F.xxhash64(*frame.columns)).alias("full_scan")]
    schema = {field.name: field.dataType.simpleString() for field in frame.schema.fields}
    if "id" in frame.columns:
        metrics.append(F.countDistinct(F.when(~blank(F.col("id")), F.col("id"))).alias("unique_ids"))
    for index, field in enumerate(frame.schema.fields):
        column = F.col(field.name)
        metrics.extend([count_when(column.isNull(), f"null_{index}"),
                        count_when(blank(column), f"blank_{index}")])
        if schema[field.name] in ("double", "float"):
            metrics.extend([count_when(F.isnan(column), f"nan_{index}"),
                            count_when(F.abs(column) == float("inf"), f"inf_{index}")])
        if field.name in features and schema[field.name] in ("double", "float", "int", "bigint"):
            metrics.extend([F.min(column).alias(f"min_{index}"), F.max(column).alias(f"max_{index}")])
    values = frame.agg(*metrics).first().asDict()
    columns = {}
    for index, name in enumerate(frame.columns):
        columns[name] = {"type": schema[name], "null": values[f"null_{index}"],
                         "blank": values[f"blank_{index}"], "nan": values.get(f"nan_{index}", 0),
                         "inf": values.get(f"inf_{index}", 0),
                         "min": values.get(f"min_{index}"), "max": values.get(f"max_{index}")}
    labels = ({str(int(row["label"])) if row["label"] in (0.0, 1.0) else str(row["label"]): row["count"]
               for row in frame.select(F.col("label").cast("double").alias("label")).groupBy("label").count().collect()}
              if "label" in frame.columns else {})
    groups = ({str(row["group"]): row["count"] for row in frame.groupBy("group").count().collect()}
              if "group" in frame.columns else {})
    return {"rows": values["rows"], "ncols": len(frame.columns), "features": features,
            "unique_ids": values.get("unique_ids", 0), "columns": columns,
            "duplicate_rows": values["rows"] - frame.dropDuplicates().count(),
            "labels": labels, "groups": groups}


def semantic_warnings(frame: DataFrame, features: list[str]) -> list[str]:
    rules = {}
    for name in features:
        column = F.col(name)
        rules[f"{name} < 0"] = column < 0
        if name in {"has_description", "has_url", "default_profile_image", "std_tweet_len_missing"}:
            rules[f"{name} ngoài {{0,1}}"] = ~column.isin(0.0, 1.0)
        if name in {"retweet_ratio", "url_ratio", "hashtag_ratio", "mention_ratio", "duplicate_ratio"}:
            rules[f"{name} ngoài [0,1]"] = (column < 0) | (column > 1)
    if {"digits_in_name", "screen_name_len"}.issubset(features):
        rules["digits_in_name > screen_name_len"] = F.col("digits_in_name") > F.col("screen_name_len")
    if {"follower_friend_ratio", "followers_count", "friends_count"}.issubset(features):
        expected = F.col("followers_count") / (F.col("friends_count") + 1)
        rules["follower_friend_ratio lệch công thức notebook (sai số tương đối 1e-9)"] = (
            F.abs(F.col("follower_friend_ratio") - expected) > F.greatest(F.lit(1.0), F.abs(expected)) * 1e-9
        )
    if not rules:
        return []
    counts = frame.agg(*[count_when(condition, f"r_{i}") for i, condition in enumerate(rules.values())]).first()
    return [f"{name}: {counts[f'r_{i}']} dòng" for i, name in enumerate(rules) if counts[f"r_{i}"]]


def assembler_smoke(frame: DataFrame, features: list[str], fill_std: bool) -> dict:
    if set(features) & FORBIDDEN:
        raise ValueError(f"Forbidden assembler inputs: {set(features) & FORBIDDEN}")
    working = frame.withColumn("label", F.col("label").cast("double"))
    if fill_std:
        # Smoke-test convention only; the stored dataset stays unchanged.
        working = working.withColumn("std_tweet_len", F.coalesce("std_tweet_len", F.lit(0.0)))
    assembler = VectorAssembler(inputCols=features, outputCol="__features", handleInvalid="error")
    assembled = assembler.transform(working)
    array = vector_to_array("__features")
    result = assembled.agg(
        F.count("*").alias("rows"), F.min(F.size(array)).alias("min_size"),
        F.max(F.size(array)).alias("max_size"),
        count_when(F.exists(array, lambda v: v.isNull() | F.isnan(v) | (F.abs(v) == float("inf"))), "invalid_vectors"),
    ).first().asDict()
    result["inputs"] = assembler.getInputCols()
    result["fill_std_in_memory"] = fill_std
    return result


def validate_dataset(stage: str, path: Path, frame: DataFrame, file_count: int,
                     profile: list[str], behavior: list[str], state: dict) -> dict:
    is_csv = path.suffix.lower() == ".csv"
    features = [] if is_csv else profile + (behavior if path.name.startswith("features_B") else [])
    info = describe(frame, features)
    info.update({"path": path, "files": file_count, "smoke": None, "warnings": [], "diagnostics_run": False})
    state["datasets"].append(info)
    name = path.name
    check(state, f"{name}: đọc toàn bộ", True, f"{info['rows']} dòng; {info['ncols']} cột; {file_count} file dữ liệu")
    check(state, f"{name}: số dòng", info["rows"] == ROWS[stage], f"thực tế={info['rows']}, hợp đồng={ROWS[stage]}")
    expected_columns = KEYS + features
    check(state, f"{name}: tên/số cột", set(frame.columns) == set(expected_columns) and len(frame.columns) == len(expected_columns),
          f"{len(features)} đặc trưng + 3 cột metadata; thiếu={sorted(set(expected_columns)-set(frame.columns))}; thừa={sorted(set(frame.columns)-set(expected_columns))}")
    check(state, f"{name}: id duy nhất", info["unique_ids"] == info["rows"],
          f"ID duy nhất hợp lệ={info['unique_ids']}; số dòng={info['rows']}")
    check(state, f"{name}: dòng trùng", info["duplicate_rows"] == 0, f"{info['duplicate_rows']} dòng trùng hoàn toàn")
    columns = info["columns"]
    label_type_ok = ("label" in frame.columns and
                     (columns["label"]["type"] == "string" if is_csv else
                      isinstance(frame.schema["label"].dataType, NumericType)))
    types_ok = (all(columns.get(c, {}).get("type") == "string" for c in ("id", "group"))
                and label_type_ok
                and all(columns.get(c, {}).get("type") == "double" for c in features))
    check(state, f"{name}: kiểu dữ liệu", types_ok, "id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double")
    invalid = {c: {k: stats[k] for k in ("null", "blank", "nan", "inf") if stats[k]}
               for c, stats in columns.items()
               if any(stats[k] for k in ("null", "blank", "nan", "inf")) and c != "std_tweet_len"}
    # Expected nulls in std_tweet_len are checked separately, never waived NaNs/infinities.
    if "std_tweet_len" in columns:
        stats = columns["std_tweet_len"]
        if stats["nan"] or stats["inf"]:
            invalid["std_tweet_len"] = {"nan": stats["nan"], "inf": stats["inf"]}
    check(state, f"{name}: null/NaN/infinity", not invalid, f"bất hợp lệ={invalid}; std_tweet_len null được xét riêng")
    expected_labels = LABELS.get(stage)
    label_ok = set(info["labels"]) == {"0", "1"} and (expected_labels is None or info["labels"] == expected_labels)
    check(state, f"{name}: nhãn", label_ok, f"thực tế={info['labels']}; dự kiến={expected_labels or 'chỉ 0/1'}")
    expected_groups = set(GROUPS[:6] if stage == "M4" else GROUPS)
    valid_groups = set(info["groups"]).issubset(expected_groups) if stage == "M2" else set(info["groups"]) == expected_groups
    check(state, f"{name}: nhóm", valid_groups,
          f"{len(info['groups'])} nhóm; " + ("sample chỉ cần nhóm hợp lệ trong 9 nhóm" if stage == "M2" else f"yêu cầu đủ {len(expected_groups)} nhóm"))
    if {"group", "label"}.issubset(frame.columns):
        expected_label = F.when(F.col("group") == "genuine_accounts", 0.0).otherwise(1.0)
        bad_mapping = frame.where(~F.col("label").cast("double").eqNullSafe(expected_label)).count()
        check(state, f"{name}: group → label", bad_mapping == 0, f"{bad_mapping} dòng sai quy tắc genuine=0, nhóm khác=1")
    complete_features = set(features).issubset(frame.columns) and types_ok
    if "std_tweet_len" in features and complete_features:
        null = F.col("std_tweet_len").isNull()
        expected_flag = null.cast("double")
        mismatches = frame.where(~F.col("std_tweet_len_missing").eqNullSafe(expected_flag)).count()
        check(state, f"{name}: cờ thiếu std", mismatches == 0,
              f"std null={columns['std_tweet_len']['null']}; cờ không khớp={mismatches}")
    if features and complete_features:
        info["warnings"] = semantic_warnings(frame, features)
        info["diagnostics_run"] = True
        try:
            smoke = assembler_smoke(frame, features, "std_tweet_len" in features)
            info["smoke"] = smoke
            passed = (smoke["rows"] == info["rows"] and smoke["min_size"] == len(features)
                      and smoke["max_size"] == len(features) and smoke["invalid_vectors"] == 0)
            check(state, f"{name}: preprocessing + VectorAssembler", passed,
                  f"{smoke['rows']} vector; kích thước={smoke['min_size']}..{smoke['max_size']}; vector lỗi={smoke['invalid_vectors']}; không có id/group/label")
        except Exception as exc:
            check(state, f"{name}: preprocessing + VectorAssembler", False, f"{type(exc).__name__}: {str(exc)[:600]}")
    elif features:
        check(state, f"{name}: preprocessing + VectorAssembler", False, "Không chạy được vì thiếu cột hoặc sai kiểu")
    return info


def ids(frame: DataFrame) -> DataFrame:
    return frame.where(~blank(F.col("id"))).select(F.col("id").cast("string").alias("id")).distinct()


def compare(left: DataFrame, right: DataFrame, name: str, state: dict,
            profile: list[str], same_set: bool = True) -> None:
    if not set(KEYS).issubset(left.columns) or not set(KEYS).issubset(right.columns):
        check(state, name, False, "Thiếu cột khóa để đối chiếu")
        return
    left_ids, right_ids = ids(left), ids(right)
    common = left_ids.join(right_ids, "id").count()
    only_left = left_ids.join(right_ids, "id", "left_anti").count()
    only_right = right_ids.join(left_ids, "id", "left_anti").count()
    check(state, name + ": ID", only_left == 0 and (not same_set or only_right == 0),
          f"chung={common}; chỉ bên trái={only_left}; chỉ bên phải={only_right}; yêu cầu={'cùng tập ID' if same_set else 'trái là tập con của phải'}")
    left = left.withColumn("id", F.col("id").cast("string")).alias("l")
    right = right.withColumn("id", F.col("id").cast("string")).alias("r")
    joined = left.join(right, "id")
    comparisons = [c for c in ["label", "group"] + profile if c in left.columns and c in right.columns]
    metrics = [count_when(~F.col(f"l.{c}").cast("double" if c == "label" else "string").eqNullSafe(
                          F.col(f"r.{c}").cast("double" if c == "label" else "string")), c)
               for c in comparisons]
    conflicts = joined.agg(*metrics).first().asDict()
    check(state, name + ": giá trị", not any(conflicts.values()), f"số dòng lệch label/group/profile={conflicts}")


def render_report(states: dict, inventory: list[dict], context: dict, profile: list[str], behavior: list[str]) -> str:
    def status(state):
        return "PASS" if state["complete"] and state["checks"] and all(p for _, p, _ in state["checks"]) else "FAIL"
    lines = ["# Kiểm tra bàn giao M2, M3, M4 — TV2", "",
             f"Thời điểm: {context['time']} (Asia/Saigon).", "",
             "Phạm vi: chỉ chuẩn bị, đọc và kiểm tra dữ liệu; không huấn luyện mô hình chính thức, không sửa code TV1.", "",
             "## 1. Tài liệu và tiêu chí", "",
             "Đã đọc `hop_dong_du_lieu.txt`, `ket_qua_kiem_tra.txt`, `config.py`, `kiem_tra_du_lieu.py`, "
             "`src/spark_session.py`, `scripts/check_processed_data.py` và toàn bộ 3 notebook `00_test_spark`, `01_eda`, `02_preprocessing_features`.", "",
             "- Hợp đồng hiện hành chốt A = **12 đặc trưng**, B = **20 đặc trưng**. Cộng `id/group/label`: **A 15 cột tổng, B 23 cột tổng**; CSV có 3 cột.",
             "- `id` là string; profile/behavior là double; nhãn 0/1. CSV được đọc string để giữ nguyên ID, nhãn được đối chiếu giá trị trước khi ép double trong phép thử.",
             "- Profile không được thiếu. B chỉ cho phép null ở `std_tweet_len`, phải khớp `std_tweet_len_missing=1`.",
             "- M2: 1.438 dòng, 375 thật/1.063 giả. M3: 14.368 dòng, đủ 9 nhóm; **bản nháp chưa lọc theo tweet, không dùng báo cáo chính thức**.",
             "- M4: 10.197 ID duy nhất/bộ, 1.083 thật/9.114 giả, cùng ID giữa CSV/A/B, 6 nhóm có tweet.",
             "- `ket_qua_kiem_tra.txt` là thống kê raw trên máy D:, không thay thế kết quả kiểm tra các file bàn giao hiện tại. Notebook không lưu output cũ.",
             "- Không chạy các cell ghi `.mode('overwrite')`. Không import `config.py` để tránh tạo thêm thư mục ngoài phạm vi; giữ nguyên `config.PROCESSED=data/processed`.", "",
             f"Môi trường chạy thực tế: `{context.get('runtime', 'Spark chưa chạy thành công')}`.", "",
             "## 2. File đã kiểm tra và bố trí thư mục", "",
             "```text", "data/", "├── M2/features_A_sample.parquet/", "├── M3/features_A_v1.parquet/",
             "├── M4/", "│   ├── accounts_final.csv", "│   ├── features_A_final.parquet/",
             "│   └── features_B_final.parquet/", "└── processed/  (giữ nguyên dữ liệu đã chuẩn bị trước)", "```", "",
             "Sơ đồ thể hiện vị trí quy định; chỉ những file có trong bảng dưới mới được xác nhận tồn tại. "
             "ZIP nguồn không bị thay đổi. Giữ nguyên các sidecar `_SUCCESS`/`.crc`; không có lồng đôi thư mục Parquet.", "",
             "| Mốc | File nguồn | Đích / trạng thái | SHA-256 nguồn |", "|---|---|---|---|"]
    for item in inventory:
        lines.append(f"| {item['stage']} | `{item['source']}` | {item['target']} | `{item.get('hash', '—')}` |")
    lines += ["", "## 3. Bảng đối chiếu thực tế", "",
              "| Mốc / bộ | Dòng thực tế / dự kiến | Cột tổng | Đặc trưng | ID duy nhất | label=0 | label=1 | Dòng trùng |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for stage, state in states.items():
        for info in state["datasets"]:
            lines.append(f"| {stage} / {info['path'].name} | {info['rows']} / {ROWS[stage]} | {info['ncols']} | "
                         f"{len(info['features'])} | {info['unique_ids']} | {info['labels'].get('0', 0)} | "
                         f"{info['labels'].get('1', 0)} | {info['duplicate_rows']} |")
    for stage, state in states.items():
        lines += ["", f"## 4.{int(stage[-1]) - 1} {stage}: {status(state)}", ""]
        if stage == "M2":
            lines += ["Chỉ dùng chạy thử preprocessing và VectorAssembler; không huấn luyện mô hình chính thức.", ""]
        if stage == "M3":
            lines += ["**Đây là bản nháp đủ 9 nhóm, chưa lọc theo tweet; chỉ dùng chạy nháp mô hình A, tuyệt đối không dùng báo cáo kết quả chính thức.**", ""]
        for name, passed, detail in state["checks"]:
            lines.append(f"- **{'PASS' if passed else 'FAIL'}** — {name}: {detail}")
        if not state["complete"]:
            lines.append("- **FAIL** — Chưa hoàn tất toàn bộ kiểm tra của mốc này; không được suy diễn PASS.")
        for info in state["datasets"]:
            lines += ["", f"### {info['path'].name}: schema và chất lượng từng cột", "",
                      f"Đã đọc {info['files']} file dữ liệu. Phân bố nhóm: `{info['groups']}`.", "",
                      "| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |",
                      "|---|---|---:|---:|---:|---:|---:|"]
            for column, stats in info["columns"].items():
                lines.append(f"| {column} | {stats['type']} | {stats['null']} | {stats['nan']} | {stats['inf']} | "
                             f"{stats['min'] if stats['min'] is not None else '—'} | {stats['max'] if stats['max'] is not None else '—'} |")
            if info["smoke"]:
                smoke = info["smoke"]
                lines += ["", f"VectorAssembler thực chạy trên **{smoke['rows']} dòng**, kích thước "
                          f"**{smoke['min_size']}–{smoke['max_size']}**, vector không hữu hạn: **{smoke['invalid_vectors']}**.",
                          f"`inputCols = {smoke['inputs']}`."]
                if smoke["fill_std_in_memory"]:
                    lines += ["", "B: chỉ trong bản sao DataFrame ở memory, thay null `std_tweet_len` bằng 0 và giữ nguyên cờ thiếu. "
                              "Đây là quy ước smoke test, chưa phải lựa chọn preprocessing chính thức; không ghi lại dữ liệu, không thêm tài khoản thiếu tweet. "
                              "Nếu đưa B thô còn null vào VectorAssembler mặc định (`handleInvalid=error`) sẽ cần bước xử lý thiếu trước. Không bỏ dòng để vượt kiểm tra."]
            lines += ["", "Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):"]
            lines.extend(f"- CẢNH BÁO: {warning}" for warning in info["warnings"])
            if not info["features"]:
                lines.append("- Không áp dụng: CSV chỉ chứa định danh và nhãn, không có cột đặc trưng.")
            elif not info["diagnostics_run"]:
                lines.append("- CHƯA KIỂM TRA: thiếu cột/sai kiểu hoặc phép chẩn đoán chưa thực thi thành công.")
            elif not info["warnings"]:
                lines.append("- Không phát hiện số âm, cờ ngoài 0/1, tỷ lệ hành vi ngoài [0,1], chữ số nhiều hơn độ dài tên hoặc tỷ lệ follower/friend lệch công thức notebook.")
    lines += ["", "## 5. Đối chiếu tên đặc trưng với hợp đồng", "",
              f"`profile_cols` ({len(profile)}): `{', '.join(profile)}`.", "",
              f"`behavior_cols` ({len(behavior)}): `{', '.join(behavior)}`.", "",
              "Assembler dùng đúng whitelist theo hợp đồng; không đưa `id`, `group`, `label`, `n_tweets`, cột test gốc, thời điểm thu thập hoặc chữ nguyên bản vào vector.", "",
              "## 6. Vấn đề cần TV1 xử lý và giới hạn kiểm tra", ""]
    failures = [(stage, name, detail) for stage, state in states.items() for name, passed, detail in state["checks"] if not passed]
    if failures:
        lines.extend(f"- **{stage} — {name}**: {detail}" for stage, name, detail in failures)
    else:
        lines.append("- Không phát hiện lỗi bàn giao vi phạm hợp đồng trong các kiểm tra đã hoàn tất; chưa có yêu cầu sửa dữ liệu gửi TV1.")
    for stage, state in states.items():
        for info in state["datasets"]:
            lines.extend(f"- Chẩn đoán để TV1 xem xét, {stage}/{info['path'].name}: {warning}" for warning in info["warnings"])
    lines += ["- Chưa có raw tweets trong các file bàn giao: chưa thể tái chứng minh độc lập mỗi ID M4 thực sự có tweet hoặc từng null std có đúng một tweet. "
              "Chỉ kiểm tra tập ID/nhóm, tính nhất quán của cờ thiếu và đối chiếu logic notebook; đây là giới hạn bằng chứng, không tự thêm điều kiện FAIL ngoài hợp đồng.",
              "- Không tự coi giá trị cực đại lớn là lỗi; bảng min/max được cung cấp để rà soát, chưa đặt ngưỡng loại ngoại lệ.",
              "- PySpark trên Windows có thể cảnh báo thiếu winutils/native Hadoop và `Access denied` từ taskkill lúc thoát. "
              "Script truyền từng file Parquet để tránh lỗi NativeIO khi liệt kê thư mục; trạng thái dữ liệu dựa trên Spark action hoàn tất, không dựa vào cảnh báo.",
              f"- Bảo vệ dữ liệu/Git: {context.get('integrity', 'chưa xác nhận')}; {context.get('git', 'chưa xác nhận')}.", "",
              "## 7. Kết luận", ""]
    if context.get("shutdown"):
        lines.insert(-3, f"- Lỗi khi dừng Spark/dọn cache: {context['shutdown']}")
    m4_pass = status(states["M4"]) == "PASS"
    if m4_pass:
        lines.append("**M4 PASS — đủ điều kiện đầu vào để TV2 triển khai pipeline huấn luyện chính thức theo hợp đồng đã kiểm tra.** "
                     "B cần xử lý null std trong pipeline và giữ cờ thiếu; chưa huấn luyện, chưa xác nhận hiệu năng hoặc cách chia train/test. "
                     "M2/M3 vẫn chỉ phục vụ thử code/chạy nháp.")
    else:
        lines.append("**M4 FAIL — chưa đủ điều kiện đầu vào để huấn luyện chính thức.** Cần xử lý các mục FAIL và chạy kiểm tra lại thành công trước khi sử dụng.")
    lines += ["", "Chạy lại:", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe scripts\\verify_m2_m3_m4.py --java-home E:\\", "```", ""]
    return "\n".join(lines)


def write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = path.read_text(encoding="utf-8")
        if previous == content:
            return
        backup = path.with_name(path.stem + ".previous_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + path.suffix)
        with backup.open("x", encoding="utf-8") as handle:
            handle.write(previous)
    path.write_text(content, encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--java-home", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "kiem_tra_M2_M3_M4.md")
    args = parser.parse_args()
    if args.java_home:
        executable = args.java_home / "bin" / ("java.exe" if os.name == "nt" else "java")
        if not executable.is_file():
            parser.error(f"Missing Java executable: {executable}")
        os.environ["JAVA_HOME"] = str(args.java_home.resolve())
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    states = {stage: {"checks": [], "datasets": [], "complete": False} for stage in HANDOFFS}
    context = {"time": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")}
    inventory, paths, protected = [], {}, {}
    # Protect all existing data, not just this run's new milestone directories.
    if (ROOT / "data").exists():
        protected.update({p: sha256(p) for p in (ROOT / "data").rglob("*") if p.is_file()})
    for name in ("hop_dong_du_lieu.txt", "ket_qua_kiem_tra.txt", "config.py", "kiem_tra_du_lieu.py", ".gitignore"):
        path = ROOT / name
        if path.is_file():
            protected[path] = sha256(path)
    for folder in ("notebooks", "src"):
        protected.update({p: sha256(p) for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts})
    profile, behavior = [], []
    spark = None
    frames = {}
    try:
        contract = (ROOT / "hop_dong_du_lieu.txt").read_text(encoding="utf-8-sig")
        profile = contract_columns(contract, "profile_cols")
        behavior = contract_columns(contract, "behavior_cols")
        contract_ok = (len(profile) == 12 and len(behavior) == 8 and not set(profile + behavior) & FORBIDDEN
                       and len(set(profile + behavior)) == 20
                       and all(value in contract for value in ("1.438", "14.368", "10.197", "1.083", "9.114", "375", "1.063")))
        if not contract_ok:
            raise ValueError("Contract differs from the requested milestone criteria; do not silently change acceptance rules")
        found = sources_in(args.downloads)
        for stage, names in HANDOFFS.items():
            print(f"\n=== Chuẩn bị {stage} ===", flush=True)
            paths[stage] = []
            for name in names:
                candidates = found[name]
                if not candidates:
                    check(states[stage], name, False, "Không tìm thấy trong Downloads hoặc dự án; cần TV1 cung cấp đường dẫn, không tạo dữ liệu")
                    inventory.append({"stage": stage, "source": name, "target": "THIẾU"})
                    continue
                hashes = {candidate: sha256(candidate) for candidate in candidates}
                protected.update(hashes)
                if len(set(hashes.values())) != 1:
                    check(states[stage], name, False, "Có nhiều bản nguồn khác nội dung; cần xác định bản chính thức: " + ", ".join(map(str, candidates)))
                    inventory.append({"stage": stage, "source": name, "target": "XUNG ĐỘT NGUỒN"})
                    continue
                source = candidates[0]
                item = {"stage": stage, "source": str(source), "hash": hashes[source], "target": "CHƯA CHUẨN BỊ"}
                inventory.append(item)
                try:
                    destination, files = prepare(source, stage)
                    paths[stage].append(destination)
                    protected.update({p: sha256(p) for p in files})
                    item["target"] = f"`{destination.relative_to(ROOT).as_posix()}` ({len(files)} file kể cả sidecar)"
                    check(states[stage], name + ": chuẩn bị", True, "CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn")
                except Exception as exc:
                    check(states[stage], name + ": chuẩn bị", False, str(exc))
                    item["target"] = "LỖI: " + str(exc)
        temporary = ROOT / "spark_tmp"
        temporary.mkdir(exist_ok=True)
        spark = (SparkSession.builder.master("local[2]").appName("VerifyM2M3M4")
                 .config("spark.driver.memory", "2g").config("spark.local.dir", str(temporary))
                 .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
                 .config("spark.sql.shuffle.partitions", "4").config("spark.sql.session.timeZone", "UTC")
                 .config("spark.sql.files.ignoreCorruptFiles", "false").config("spark.sql.files.ignoreMissingFiles", "false")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        java = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
        context["runtime"] = f"Python {sys.version.split()[0]} ({sys.executable}); Spark {spark.version}; Java {java}"
        print(context["runtime"], flush=True)
        environment_ok = sys.version_info[:2] == (3, 11) and spark.version == "3.5.3" and java.startswith("17.")
        for stage in HANDOFFS:
            state = states[stage]
            check(state, "Môi trường", environment_ok, context["runtime"])
            for path in paths[stage]:
                print(f"\n=== Kiểm tra {stage}/{path.name} ===", flush=True)
                try:
                    frame, file_count = load_frame(spark, path)
                    frame = frame.cache()
                    frames[(stage, path.name)] = frame
                    frame.printSchema()
                    validate_dataset(stage, path, frame, file_count, profile, behavior, state)
                except Exception as exc:
                    check(state, path.name + ": Spark thực thi", False, f"{type(exc).__name__}: {str(exc)[:1000]}")
                    traceback.print_exc()
            state["complete"] = len(state["datasets"]) == len(HANDOFFS[stage])
        comparisons = [
            (("M4", "features_A_final.parquet"), ("M4", "accounts_final.csv"), "M4", "M4 A ↔ CSV", True, []),
            (("M4", "features_B_final.parquet"), ("M4", "accounts_final.csv"), "M4", "M4 B ↔ CSV", True, []),
            (("M4", "features_A_final.parquet"), ("M4", "features_B_final.parquet"), "M4", "M4 A ↔ B", True, profile),
        ]
        for left, right, stage, name, same_set, compare_features in comparisons:
            if left not in frames or right not in frames:
                check(states[stage], name, False, "Thiếu dữ liệu/đọc Spark chưa thành công")
                continue
            try:
                compare(frames[left], frames[right], name, states[stage], compare_features, same_set)
            except Exception as exc:
                check(states[stage], name, False, f"{type(exc).__name__}: {str(exc)[:1000]}")
    except Exception as exc:
        traceback.print_exc()
        for state in states.values():
            check(state, "Thực thi tổng thể", False, f"{type(exc).__name__}: {str(exc)[:1000]}")
    finally:
        if spark is not None:
            try:
                for frame in frames.values():
                    frame.unpersist()
                spark.stop()
            except Exception as exc:
                context["shutdown"] = str(exc)
        changed = [str(p) for p, digest in protected.items() if not p.is_file() or sha256(p) != digest]
        context["integrity"] = f"SHA-256 {len(protected)} file nguồn/dữ liệu/tài liệu/code TV1 không đổi" if not changed else f"FILE ĐÃ THAY ĐỔI: {changed}"
        ignore_path = ROOT / ".gitignore"
        ignore = ignore_path.read_text(encoding="utf-8-sig").splitlines() if ignore_path.is_file() else []
        ignored = "data/" in ignore or "/data/" in ignore
        context["git"] = (".gitignore có data/, bao phủ toàn bộ M2/M3/M4 và processed; không đẩy dữ liệu lên GitHub" if ignored else ".gitignore thiếu quy tắc data/")
        if not (ROOT / ".git").exists():
            context["git"] += "; thư mục hiện chưa có .git"
        for state in states.values():
            check(state, "Toàn vẹn dữ liệu/code TV1", not changed, context["integrity"])
            check(state, "Gitignore dữ liệu", ignored, context["git"])
        write_report(args.report, render_report(states, inventory, context, profile, behavior))
        print("\n========== TÓM TẮT KIỂM TRA M2 / M3 / M4 ==========", flush=True)
        overall = True
        for stage, state in states.items():
            passed = state["complete"] and bool(state["checks"]) and all(ok for _, ok, _ in state["checks"])
            overall = overall and passed
            print(f"{stage}: {'PASS' if passed else 'FAIL'}", flush=True)
            for info in state["datasets"]:
                print(f"  {info['path'].name}: rows={info['rows']}, columns={info['ncols']}, features={len(info['features'])}, "
                      f"unique_ids={info['unique_ids']}, labels={info['labels']}", flush=True)
        m4 = states["M4"]
        ready = m4["complete"] and bool(m4["checks"]) and all(ok for _, ok, _ in m4["checks"])
        print(f"M4 đủ điều kiện đầu vào huấn luyện chính thức: {'CÓ (B cần xử lý std null trong pipeline)' if ready else 'CHƯA'}", flush=True)
        print("M3 chỉ chạy nháp, chưa lọc theo tweet; không dùng báo cáo chính thức. Chưa huấn luyện mô hình.", flush=True)
        print(f"Báo cáo: {args.report.resolve()}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
