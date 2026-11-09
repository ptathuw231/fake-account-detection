"""Locked M4 training: select all six pipelines before evaluating the holdout.

Only the saved official split is accepted. No function fabricates data, recreates
a split, overwrites an artifact, or substitutes pickle for Spark persistence.
This module is imported by notebook 04 after the repository migration passes.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

from pyspark.ml import PipelineModel
from pyspark.ml.feature import ImputerModel, StandardScalerModel, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window, functions as F
from pyspark.sql.types import DoubleType, NumericType, StringType

from src.evaluate import RESULT_COLUMNS, evaluate_binary
from src.models import (
    FEATURE_VECTOR_COL, WEIGHT_COL, apply_class_weights, build_cross_validator,
    compute_class_weights, load_feature_columns,
)
from src.splits import assign_cv_folds, load_id_csv, validate_split


NAMES = ("LR_A", "DT_A", "RF_A", "LR_B", "DT_B", "RF_B")
GROUPS = ("genuine_accounts", "fake_followers", "social_spambots_1",
          "social_spambots_2", "social_spambots_3", "traditional_spambots_1")
EXPECTED_LABELS = {"0": 1083, "1": 9114}
SPLIT_METHOD = "guide_5.6_sklearn_group_stratified_80_20_stable_id_order"
ORIGIN = "https://github.com/ptathuw231/fake-account-detection.git"


def _now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def _run_id():
    return datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        stream.write("\n")


def _log(path, message):
    line = f"{_now()} {message}"
    print(line, flush=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _count(condition, name):
    return F.count(F.when(condition, 1)).alias(name)


def _bad_key(column):
    return column.isNull() | (F.trim(column.cast("string")) == "")


def _labels(frame):
    result = {}
    for row in frame.groupBy("label").count().collect():
        value = row["label"]
        if value is None or value not in (0, 1):
            raise ValueError(f"Invalid binary label: {value!r}")
        result[str(int(value))] = int(row["count"])
    return result


def _git(root):
    if not (root / ".git").exists():
        raise ValueError("Official M4 training requires the actual cloned repository")
    def read(*arguments):
        return subprocess.run(["git", "-C", str(root), *arguments], check=True,
                              capture_output=True, text=True).stdout.strip()
    info = {"origin": read("remote", "get-url", "origin"),
            "commit": read("rev-parse", "HEAD"), "branch": read("branch", "--show-current")}
    if info["origin"].removesuffix(".git").rstrip("/") != ORIGIN.removesuffix(".git"):
        raise ValueError(f"Unexpected repository origin: {info['origin']}")
    return info


def _inventory(root):
    return sorted(p.relative_to(root).as_posix()
                  for p in (root / "data" / "M4").rglob("*") if p.is_file())


def _assert_inputs(data):
    root = data["root"]
    if _inventory(root) != data["m4_inventory"]:
        raise ValueError("The M4 file inventory changed after it was locked")
    changed = [name for name, digest in data["source_sha256"].items()
               if not (root / name).is_file() or _sha(root / name) != digest]
    if changed:
        raise ValueError(f"Frozen source/split/code files changed: {changed}")
    if _git(root) != data["provenance"]["git"]:
        raise ValueError("Repository origin, commit or branch changed during this run")


def _read_parquet(spark, path):
    files = sorted(p for p in path.glob("*.parquet") if p.is_file())
    if not files or any(p.parent != path for p in path.rglob("*.parquet")):
        raise ValueError(f"Missing or nested Parquet data files: {path}")
    for file in files:
        with file.open("rb") as stream:
            start = stream.read(4)
            stream.seek(-4, os.SEEK_END)
            end = stream.read(4)
        if start != b"PAR1" or end != b"PAR1":
            raise ValueError(f"Invalid Parquet header/footer: {file}")
    # Python file enumeration avoids Hadoop's Windows directory listing.
    return spark.read.option("mergeSchema", True).option("ignoreCorruptFiles", False).parquet(
        *[file.as_uri() for file in files])


def _validate_table(frame, columns, name):
    expected = ["id", "group", "label"] + columns
    if len(frame.columns) != len(expected) or set(frame.columns) != set(expected):
        raise ValueError(f"{name}: schema column names differ from the contract")
    if any(not isinstance(frame.schema[c].dataType, StringType) for c in ("id", "group")):
        raise ValueError(f"{name}: id and group must remain strings")
    if not isinstance(frame.schema["label"].dataType, NumericType):
        raise ValueError(f"{name}: label must be numeric 0/1")
    if any(not isinstance(frame.schema[c].dataType, DoubleType) for c in columns):
        raise ValueError(f"{name}: all contract features must have double type")
    expressions = [F.count("*").alias("rows"), F.countDistinct("id").alias("ids"),
                   F.min(F.xxhash64(*frame.columns)).alias("full_scan"),
                   _count(_bad_key(F.col("id")) | _bad_key(F.col("group")), "bad_keys"),
                   _count(F.col("label").isNull() | ~F.col("label").isin(0, 1), "bad_labels"),
                   _count(~F.col("group").isin(*GROUPS), "bad_groups"),
                   _count(~F.col("label").eqNullSafe(
                       F.when(F.col("group") == "genuine_accounts", 0.0).otherwise(1.0)), "bad_mapping")]
    for index, column in enumerate(columns):
        value = F.col(column)
        invalid = F.isnan(value) | (F.abs(value) == float("inf"))
        if column != "std_tweet_len":
            invalid = invalid | value.isNull()
        expressions.append(_count(invalid, f"bad_{index}"))
    if "std_tweet_len" in columns:
        expressions.extend([
            _count(F.col("std_tweet_len").isNull(), "std_null"),
            _count(~F.col("std_tweet_len_missing").eqNullSafe(
                F.col("std_tweet_len").isNull().cast("double")), "bad_std_flag")])
    values = frame.agg(*expressions).first().asDict()
    failures = {key: value for key, value in values.items() if key.startswith("bad_") and value}
    distribution = _labels(frame)
    groups = {row["group"]: int(row["count"]) for row in frame.groupBy("group").count().collect()}
    if values["rows"] != 10197 or values["ids"] != 10197 or distribution != EXPECTED_LABELS or failures:
        raise ValueError(f"{name}: invalid official data: {values}; labels={distribution}")
    if set(groups) != set(GROUPS):
        raise ValueError(f"{name}: expected all six official groups, found {groups}")
    return {"rows": values["rows"], "unique_ids": values["ids"], "features": len(columns),
            "labels": distribution, "groups": groups, "std_tweet_len_null": values.get("std_null", 0)}


def load_locked_m4(spark, root, seed=42):
    """Read and verify the saved M4 split; never generate replacement IDs.

    Returned train A/B include the same fixed TRAIN-derived class_weight and
    cv_fold mapping. Returned test A/B are untouched feature tables, with no
    model predictions or fitted preprocessing. All source checks are read-only.
    """
    root = Path(root).resolve()
    cached = []
    try:
        if seed != 42:
            raise ValueError("The locked official protocol uses seed 42")
        expected_python = (root / ".venv" / "Scripts" / "python.exe").resolve()
        if Path(sys.executable).resolve() != expected_python:
            raise ValueError(f"Select the cloned project's Python interpreter: {expected_python}")
        java = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
        if sys.version_info[:2] != (3, 11) or spark.version != "3.5.3" or not java.startswith("17."):
            raise ValueError("M4 requires Python 3.11, Spark 3.5.3 and Java 17")
        for function in (load_feature_columns, evaluate_binary, validate_split):
            if Path(function.__code__.co_filename).resolve().parents[1] != root:
                raise ValueError("A cached TV2 module comes from another workspace; restart the kernel")
        git = _git(root)
        profile, behavior = load_feature_columns(root)
        source = root / "data" / "M4"
        processed = root / "data" / "processed"
        required = [source / "accounts_final.csv", processed / "train_ids.csv",
                    processed / "test_ids.csv", processed / "split_manifest.json"]
        if any(not p.is_file() for p in required):
            raise FileNotFoundError("Locked accounts/train_ids/test_ids/split_manifest are required; no fallback split is permitted")
        manifest = json.loads(required[-1].read_text(encoding="utf-8-sig"))
        expected_hashes = {"accounts_sha256": _sha(required[0]), "train_sha256": _sha(required[1]),
                           "test_sha256": _sha(required[2])}
        if manifest.get("seed") != seed or manifest.get("method") != SPLIT_METHOD:
            raise ValueError("Saved split seed/method differs from the locked protocol")
        if any(manifest.get(key) != value for key, value in expected_hashes.items()):
            raise ValueError("Saved split/source checksum differs from its manifest")
        names = _inventory(root) + [p.relative_to(root).as_posix() for p in required[1:]]
        names += ["hop_dong_du_lieu.txt", "config.py", "src/models.py", "src/evaluate.py", "src/splits.py"]
        module = Path(__file__).resolve()
        if not module.is_relative_to(root):
            raise ValueError("Import official_training from the cloned repository")
        names.append(module.relative_to(root).as_posix())
        frozen = {name: _sha(root / name) for name in sorted(set(names))}
        def cache(frame):
            frame = frame.cache()
            cached.append(frame)
            return frame
        raw_accounts = (spark.read.option("header", True).option("inferSchema", False)
                        .option("mode", "FAILFAST").csv(required[0].as_uri()))
        accounts = cache(raw_accounts.withColumn("label", F.col("label").cast("double")))
        a, b = cache(_read_parquet(spark, source / "features_A_final.parquet")), cache(_read_parquet(spark, source / "features_B_final.parquet"))
        summaries = {"accounts": _validate_table(accounts, [], "accounts"),
                     "A": _validate_table(a, profile, "A"),
                     "B": _validate_table(b, profile + behavior, "B")}
        train_ids, test_ids = cache(load_id_csv(spark, required[1])), cache(load_id_csv(spark, required[2]))
        split = validate_split(accounts, train_ids, test_ids, a, b)
        if split["train"] != 8157 or split["test"] != 2040:
            raise ValueError(f"Locked 80/20 split must be 8157/2040: {split}")
        for name, frame in (("A", a), ("B", b)):
            joined = frame.alias("f").join(accounts.alias("k"), "id")
            conflicts = joined.where(~F.col("f.group").eqNullSafe(F.col("k.group")) |
                                     ~F.col("f.label").cast("double").eqNullSafe(F.col("k.label"))).count()
            if conflicts:
                raise ValueError(f"{name}: label/group disagree with accounts_final")
        ab = a.alias("a").join(b.alias("b"), "id")
        mismatches = ab.agg(*[_count(~F.col(f"a.{c}").eqNullSafe(F.col(f"b.{c}")), c)
                              for c in profile]).first().asDict()
        if any(mismatches.values()):
            raise ValueError(f"A/B profile values disagree: {mismatches}")
        plain_train = {name: cache(frame.join(train_ids.select("id"), "id").withColumn("label", F.col("label").cast("double")))
                       for name, frame in (("A", a), ("B", b))}
        tests = {name: cache(frame.join(test_ids.select("id"), "id").withColumn("label", F.col("label").cast("double")))
                 for name, frame in (("A", a), ("B", b))}
        weights = compute_class_weights(plain_train["A"])
        folds = cache(assign_cv_folds(plain_train["A"].select("id", "group", "label"), 3, seed).select("id", "cv_fold"))
        trains = {name: cache(apply_class_weights(frame, weights).join(folds, "id"))
                  for name, frame in plain_train.items()}
        for name in ("A", "B"):
            if trains[name].count() != 8157 or tests[name].count() != 2040:
                raise ValueError(f"{name}: joining the locked split changed row counts")
        summary = {"datasets": summaries, "train": 8157, "test": 2040, "split": split,
                   "train_labels": _labels(trains["A"]), "test_labels": _labels(tests["A"]),
                   "folds": [r.asDict() for r in trains["A"].groupBy("cv_fold", "label").count().orderBy("cv_fold", "label").collect()]}
        provenance = {"root": str(root), "seed": seed, "git": git, "split_manifest": manifest,
                      "source_sha256": frozen, "runtime": f"Python {sys.version.split()[0]}; Spark {spark.version}; Java {java}",
                      "loaded_at": _now()}
        data = {"root": root, "spark": spark, "seed": seed, "columns": {"A": profile, "B": profile + behavior},
                "accounts": accounts, "features": {"A": a, "B": b}, "train": trains, "test": tests,
                "weights": weights, "source_sha256": frozen, "m4_inventory": _inventory(root),
                "summary": summary, "provenance": provenance, "_cached": cached, "_smoke_passed": False}
        _assert_inputs(data)
        print("M4 LOCKED: source/manifest/schema/labels/groups/ID/profile checks PASS; TRAIN=8157 TEST=2040", flush=True)
        return data
    except Exception:
        for frame in reversed(cached):
            try:
                frame.unpersist()
            except Exception:
                pass
        raise


def _grid(cv):
    return [{param.name: value for param, value in mapping.items()}
            for mapping in cv.getEstimatorParamMaps()]


def _plan_body(plan):
    return {key: value for key, value in plan.items() if key not in ("digest", "json", "cv_estimators")}


def _assert_plan(plan):
    if _digest(_plan_body(plan)) != plan.get("digest"):
        raise ValueError("The frozen official plan was changed")
    if tuple(item["name"] for item in plan["experiments"]) != NAMES:
        raise ValueError("The official plan must contain exactly the six ordered experiments")


def build_official_plan(data):
    """Freeze the complete full-size grids; do not fit a model or inspect TEST."""
    _assert_inputs(data)
    experiments = []
    for feature_set in ("A", "B"):
        for model in ("LR", "DT", "RF"):
            cv = build_cross_validator(model, data["columns"][feature_set], seed=data["seed"],
                                       num_folds=3, smoke=False, fold_col="cv_fold")
            grid = _grid(cv)
            if len(grid) != {"LR": 3, "DT": 2, "RF": 4}[model]:
                raise ValueError(f"Unexpected official {model} grid: {grid}")
            experiments.append({"name": f"{model}_{feature_set}", "model": model, "feature_set": feature_set,
                                "feature_cols": list(data["columns"][feature_set]), "grid": grid,
                                "candidates": len(grid)})
    plan = {"seed": data["seed"], "num_folds": 3, "selection_metric": "f1_fake",
            "selection_metric_label": 1, "smoke": False, "experiments": experiments,
            "class_weights": {str(k): v for k, v in data["weights"].items()},
            "input_digest": _digest(data["source_sha256"])}
    plan["digest"] = _digest(plan)
    plan["json"] = json.loads(_json(_plan_body(plan)))
    return plan


def _parameter_metadata(value):
    """Normalize metadata only; never change the actual Spark parameter values.

    Imputer's default missingValue is NaN. Tagged values make its saved/reloaded
    parameter comparison stable and keep evidence strict JSON (allow_nan=False).
    Nonfinite metric or CV values remain errors in their separate validators.
    """
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "NaN"}
        if math.isinf(value):
            return {"__float__": "+Infinity" if value > 0 else "-Infinity"}
        return value
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, dict):
        return {str(key): _parameter_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_parameter_metadata(item) for item in value]
    # Some optional ML parameters are NumPy arrays/scalars. Their ordinary
    # list/scalar representations are normalized by the same rules.
    if hasattr(value, "tolist"):
        return _parameter_metadata(value.tolist())
    raise TypeError(f"Unsupported parameter metadata type: {type(value).__name__}")


def _parameters(model):
    return [{"class": type(stage).__name__,
             "params": {param.name: _parameter_metadata(value)
                        for param, value in stage.extractParamMap().items()}}
            for stage in model.stages]


def _parameter_snapshot(stage):
    """Compare effective values by name, retaining explicit/default provenance."""
    effective = {param.name: value for param, value in stage.extractParamMap().items()}
    params = {}
    for param in stage.params:
        state = {"defined": param.name in effective, "isSet": stage.isSet(param),
                 "hasDefault": stage.hasDefault(param)}
        if state["defined"]:
            value = stage.getOrDefault(param)
            state.update({"value": _parameter_metadata(value), "type": type(value).__name__})
            if state["value"] != _parameter_metadata(effective[param.name]):
                raise ValueError(f"{stage.uid}.{param.name}: effective parameter APIs disagree")
        params[param.name] = state
    return {"class": f"{type(stage).__module__}.{type(stage).__name__}",
            "uid": stage.uid, "params": params}


def _inactive_imputer_output_default(before, after, name):
    """Spark 3.5.3 regenerates this Python-only default on model load.

    HasOutputCol initializes a UID-based default before _from_java resets the
    wrapper UID. It is unused ONLY in explicitly configured multi-column mode.
    Do not exempt explicit outputCol values or any active outputCols setting.
    """
    if name != "outputCol" or not before["class"].endswith(".ImputerModel"):
        return False
    for stage in (before, after):
        params = stage["params"]
        single = params.get("outputCol", {})
        inputs, outputs = params.get("inputCols", {}), params.get("outputCols", {})
        if (single.get("isSet") is not False or not single.get("hasDefault")
                or params.get("inputCol", {}).get("isSet") is not False
                or not inputs.get("isSet") or not outputs.get("isSet")
                or not isinstance(inputs.get("value"), list) or not inputs["value"]
                or not isinstance(outputs.get("value"), list)
                or len(inputs["value"]) != len(outputs["value"])
                or not isinstance(single.get("value"), str)
                or re.fullmatch(r"Imputer(?:Model)?_[0-9a-f]+__output", single["value"]) is None):
            return False
    return all(before["params"][key]["value"] == after["params"][key]["value"]
               for key in ("inputCols", "outputCols"))


def _compare_pipeline_parameters(best, loaded):
    before = [_parameter_snapshot(stage) for stage in best.stages]
    after = [_parameter_snapshot(stage) for stage in loaded.stages]
    result = {"status": "PASS", "before_stage_count": len(before), "after_stage_count": len(after),
              "before": before, "after": after, "differences": [], "inactive_defaults": [],
              "representation_changes": []}
    if len(before) != len(after):
        result["differences"].append({"parameter": "stage_count", "before": len(before), "after": len(after)})
    for index, (left, right) in enumerate(zip(before, after)):
        print(f"PERSIST STAGE {index}: {left['class']} -> {right['class']}", flush=True)
        if left["class"] != right["class"]:
            result["differences"].append({"stage": index, "parameter": "stage_class",
                                          "before": left["class"], "after": right["class"]})
            continue
        for name in sorted(left["params"].keys() | right["params"].keys()):
            a, b = left["params"].get(name), right["params"].get(name)
            detail = {"stage": index, "class": left["class"], "parameter": name, "before": a, "after": b}
            same = (a is not None and b is not None and a["defined"] == b["defined"]
                    and a.get("value") == b.get("value"))
            if not same:
                inactive = _inactive_imputer_output_default(left, right, name)
                result["inactive_defaults" if inactive else "differences"].append(detail)
                print("PERSIST INACTIVE DEFAULT:" if inactive else "PERSIST PARAMETER MISMATCH:",
                      _json(detail), flush=True)
            elif a != b:
                # Source (explicit/default), Python numeric type and Param
                # object identity do not change an equal effective value.
                result["representation_changes"].append(detail)
    if result["differences"]:
        result["status"] = "FAIL"
    return result


def _validate_pipeline(model, columns, model_name):
    stages = model.stages
    expected_count = 4 if model_name == "LR" else 3
    if len(stages) != expected_count or not isinstance(stages[0], ImputerModel) or not isinstance(stages[1], VectorAssembler):
        raise ValueError("The selected model is not a full fitted preprocessing/classifier pipeline")
    if stages[0].getInputCols() != columns or stages[0].getStrategy() != "median":
        raise ValueError("Imputer differs from the approved feature whitelist/median strategy")
    if stages[1].getInputCols() != stages[0].getOutputCols() or stages[1].getHandleInvalid() != "error":
        raise ValueError("Assembler differs from the fitted imputer outputs")
    scalers = [stage for stage in stages if isinstance(stage, StandardScalerModel)]
    if len(scalers) != (1 if model_name == "LR" else 0):
        raise ValueError("Only Logistic Regression may use StandardScaler")
    if scalers and (not scalers[0].getWithStd() or scalers[0].getWithMean()):
        raise ValueError("LR scaler must use withStd=True, withMean=False")
    if stages[-1].getWeightCol() != WEIGHT_COL:
        raise ValueError("The classifier does not use the locked TRAIN-derived class weight")
    surrogate = stages[0].surrogateDF
    invalid = surrogate.agg(*[_count(F.col(c).isNull() | F.isnan(c) | (F.abs(F.col(c)) == float("inf")), c)
                             for c in columns]).first().asDict()
    if any(invalid.values()):
        raise ValueError(f"Fitted median imputer contains nonfinite surrogates: {invalid}")


def _vector_check(predictions, columns, expected_rows):
    values = vector_to_array(FEATURE_VECTOR_COL)
    result = predictions.agg(F.count("*").alias("rows"), F.min(F.size(values)).alias("min_size"),
                             F.max(F.size(values)).alias("max_size"),
                             _count(F.exists(values, lambda v: v.isNull() | F.isnan(v) |
                                             (F.abs(v) == float("inf"))), "invalid_vectors")).first().asDict()
    if (result["rows"] != expected_rows or result["min_size"] != len(columns)
            or result["max_size"] != len(columns) or result["invalid_vectors"]):
        raise ValueError(f"Preprocessing failed to produce complete finite vectors: {result}")
    return result


def _reference(train, per_group=10):
    window = Window.partitionBy("group").orderBy("id")
    return train.withColumn("__reference_row", F.row_number().over(window)).where(
        F.col("__reference_row") <= per_group).drop("__reference_row")


def _model_inventory(path):
    return {p.relative_to(path).as_posix(): _sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def _compare_predictions(reference, before, after):
    """Check real TRAIN identities and finite binary outputs; never score TEST."""
    atol, rtol = 1e-12, 1e-10
    result = {"status": "FAIL", "atol": atol, "rtol": rtol,
              "numeric_rule": "abs(after-before) <= atol + rtol*abs(before)"}
    identities = {}
    for name, frame in (("reference", reference), ("before", before), ("after", after)):
        identities[name] = frame.agg(F.count("*").alias("rows"),
                                     F.countDistinct("id").alias("unique_ids"),
                                     _count(_bad_key(F.col("id")), "invalid_ids")).first().asDict()
    result["identities"] = identities
    n = identities["reference"]["rows"]
    if not n or any(info["rows"] != n or info["unique_ids"] != n or info["invalid_ids"]
                    for info in identities.values()):
        result["error"] = "Empty reference, changed row counts, duplicate or invalid IDs"
        return result
    result["reference_ids_sha256"] = _digest([row["id"] for row in reference.select("id").orderBy("id").collect()])
    id_differences = {}
    for name, frame in (("before", before), ("after", after)):
        id_differences[f"{name}_missing"] = reference.select("id").join(frame.select("id"), "id", "left_anti").count()
        id_differences[f"{name}_extra"] = frame.select("id").join(reference.select("id"), "id", "left_anti").count()
    result["id_differences"] = id_differences
    if any(id_differences.values()):
        result["error"] = "Output ID sets differ from the same TRAIN reference"
        return result
    invalid = {}
    for name, frame in (("before", before), ("after", after)):
        conditions = {"prediction": F.col("prediction").isNull() | F.isnan("prediction")
                      | ~F.col("prediction").isin(0.0, 1.0)}
        for column in ("raw", "probability"):
            values = F.col(column)
            conditions[column] = (values.isNull() | (F.size(values) != 2)
                                  | F.exists(values, lambda v: v.isNull() | F.isnan(v)
                                             | (F.abs(v) == float("inf"))))
        invalid[name] = frame.agg(*[_count(F.coalesce(condition, F.lit(True)), column)
                                    for column, condition in conditions.items()]).first().asDict()
    result["invalid_outputs"] = invalid
    if any(count for counts in invalid.values() for count in counts.values()):
        result["error"] = "Nonfinite/invalid binary predictions or vector dimensions"
        return result
    joined = before.alias("a").join(after.alias("b"), "id")
    aggregations = [F.count("*").alias("matched"),
                    _count(~F.col("a.prediction").eqNullSafe(F.col("b.prediction")), "prediction")]
    for column in ("raw", "probability"):
        a, b = F.col(f"a.{column}"), F.col(f"b.{column}")
        violations = F.zip_with(a, b, lambda x, y: F.abs(y - x) > F.lit(atol) + F.lit(rtol) * F.abs(x))
        absolute = F.zip_with(a, b, lambda x, y: F.abs(y - x))
        aggregations.extend([_count(F.coalesce(F.exists(violations, lambda v: v), F.lit(True)), column),
                             _count(~a.eqNullSafe(b), f"{column}_exact_differences"),
                             F.max(F.array_max(absolute)).alias(f"{column}_max_abs_error")])
    result["comparison"] = joined.agg(*aggregations).first().asDict()
    checks = result["comparison"]
    if checks["matched"] != n or any(checks[column] for column in ("prediction", "raw", "probability")):
        result["error"] = "Saved/reloaded predictions differ beyond the required tolerance"
        return result
    result["status"] = "PASS"
    return result


def _save_reload(best, path, reference, columns, model_name):
    """Exercise real built-in Spark persistence and compare real TRAIN outputs."""
    if path.exists():
        raise FileExistsError(f"A model path already exists; no overwrite is allowed: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _validate_pipeline(best, columns, model_name)
    best.write().save(path.as_uri())
    loaded = PipelineModel.load(path.as_uri())
    parameters = _compare_pipeline_parameters(best, loaded)
    parameter_path = path.with_name(path.name + "_parameter_comparison.json")
    _write_json(parameter_path, parameters)
    if parameters["status"] != "PASS":
        raise ValueError(f"Reloaded pipeline stage parameters differ: {_json(parameters['differences'])}; {parameter_path}")
    _validate_pipeline(loaded, columns, model_name)
    before = after = None
    try:
        before = best.transform(reference).select("id", "prediction",
                   vector_to_array("rawPrediction").alias("raw"),
                   vector_to_array("probability").alias("probability")).cache()
        after = loaded.transform(reference).select("id", "prediction",
                  vector_to_array("rawPrediction").alias("raw"),
                  vector_to_array("probability").alias("probability")).cache()
        predictions = _compare_predictions(reference, before, after)
        prediction_path = path.with_name(path.name + "_prediction_comparison.json")
        _write_json(prediction_path, predictions)
        if predictions["status"] != "PASS":
            raise ValueError(f"Saved/reloaded predictions differ: {_json(predictions)}; {prediction_path}")
        files = _model_inventory(path)
        if not files:
            raise ValueError("Spark save returned without any persistent model files")
        return loaded, {"status": "PASS", "reference_scope": "REAL_TRAIN_ONLY",
                        "rows": predictions["identities"]["reference"]["rows"],
                        "comparison": predictions["comparison"], "parameters": parameters,
                        "predictions": predictions, "parameter_report": str(parameter_path),
                        "prediction_report": str(prediction_path), "files_sha256": files}
    finally:
        for frame in (before, after):
            if frame is not None:
                frame.unpersist()


def run_minimal_smoke(data):
    """Run B/DT one-candidate 3-fold CV plus real save/reload on TRAIN only.

    At most 100 real rows per group are selected. If needed, an actual missing
    std row replaces one sampled row in its group, retaining the <=100 limit.
    NativeIO/persistence failures are reported as FAIL; no fallback serializer.
    """
    data["_smoke_passed"] = False
    directory = data["root"] / "results" / "smoke_M4" / _run_id()
    directory.mkdir(parents=True, exist_ok=False)
    logfile = directory / "smoke.log"
    result = {"status": "FAIL", "result_dir": str(directory), "logfile": str(logfile),
              "scope": "M4_REAL_TRAIN_ONLY_NO_TEST_EVALUATION", "errors": [],
              "input_digest": _digest(data["source_sha256"]), "started_at": _now()}
    sample = prediction = None
    try:
        _assert_inputs(data)
        _log(logfile, "START: B TRAIN subset, <=100 real accounts/group; no TEST transform/evaluation")
        base = data["train"]["B"].drop(WEIGHT_COL, "cv_fold")
        window = Window.partitionBy("group").orderBy(F.xxhash64(F.lit(data["seed"]), "id"), "id")
        sample = base.withColumn("__smoke_rank", F.row_number().over(window)).where(
            F.col("__smoke_rank") <= 100).drop("__smoke_rank")
        real_null = base.where(F.col("std_tweet_len").isNull()).orderBy("id").select("id", "group").first()
        has_null = sample.where(F.col("std_tweet_len").isNull()).limit(1).count() > 0
        if real_null is not None and not has_null:
            group = real_null["group"]
            group_size = sample.where(F.col("group") == group).count()
            if group_size >= 100:
                victim = sample.where(F.col("group") == group).orderBy(F.col("id").desc()).select("id").first()["id"]
                sample = sample.where(F.col("id") != victim)
            sample = sample.unionByName(base.where(F.col("id") == real_null["id"]))
        sample = assign_cv_folds(apply_class_weights(sample, data["weights"]), 3, data["seed"]).cache()
        sample_n = sample.count()
        group_counts = {r["group"]: int(r["count"]) for r in sample.groupBy("group").count().collect()}
        if not group_counts or max(group_counts.values()) > 100:
            raise ValueError(f"Smoke subset violates <=100 accounts/group: {group_counts}")
        nulls = sample.where(F.col("std_tweet_len").isNull()).count()
        if real_null is not None and not nulls:
            raise ValueError("Smoke subset lost all available real std null rows")
        flags = sample.where(~F.col("std_tweet_len_missing").eqNullSafe(
            F.col("std_tweet_len").isNull().cast("double"))).count()
        if flags:
            raise ValueError("Smoke sampling changed the real std missing flag")
        result.update({"rows": sample_n, "groups": group_counts, "std_tweet_len_null": nulls,
                       "labels": _labels(sample), "original_null_and_flag_preserved": True})
        cv = build_cross_validator("DT", data["columns"]["B"], seed=data["seed"], num_folds=3,
                                   smoke=True, fold_col="cv_fold")
        cv.setEstimatorParamMaps([cv.getEstimatorParamMaps()[0]])
        _log(logfile, f"FIT: DT CV3 one candidate on {sample_n} real TRAIN accounts; std null={nulls}")
        started = perf_counter()
        fitted = cv.fit(sample)
        result["train_time_s"] = perf_counter() - started
        scores = [float(v) for v in fitted.avgMetrics]
        if len(scores) != 1 or not math.isfinite(scores[0]) or not 0 <= scores[0] <= 1:
            raise ValueError(f"Invalid smoke CV score: {scores}")
        best = fitted.bestModel
        _validate_pipeline(best, data["columns"]["B"], "DT")
        prediction = best.transform(sample).cache()
        result["vectors"] = _vector_check(prediction, data["columns"]["B"], sample_n)
        output = dict(zip(best.stages[0].getInputCols(), best.stages[0].getOutputCols()))["std_tweet_len"]
        imputed_null_errors = prediction.where(F.col("std_tweet_len").isNull() &
            (F.col(output).isNull() | F.isnan(output) | (F.abs(F.col(output)) == float("inf")))).count()
        if imputed_null_errors:
            raise ValueError("Median imputer did not produce finite values for real std nulls")
        _log(logfile, "PERSIST: built-in PipelineModel.save then PipelineModel.load; compare real TRAIN outputs")
        loaded, persistence = _save_reload(best, directory / "model", sample,
                                           data["columns"]["B"], "DT")
        result["persistence"] = persistence
        result["cv_f1_fake"] = scores[0]
        _assert_inputs(data)
        result["status"] = "PASS"
        _log(logfile, "PASS: CV, finite20-feature preprocessing, median null handling, save/reload/prediction equality")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        _log(logfile, "FAIL: " + result["errors"][-1] + "\n" + traceback.format_exc())
    finally:
        for frame in (prediction, sample):
            if frame is not None:
                try:
                    frame.unpersist()
                except Exception as exc:
                    result["errors"].append(f"Cache cleanup: {type(exc).__name__}: {exc}")
                    result["status"] = "FAIL"
        result["finished_at"] = _now()
        _write_json(directory / "smoke_summary.json", result)
        data["_smoke_result"] = result
        data["_smoke_summary"] = directory / "smoke_summary.json"
        data["_smoke_summary_sha"] = _sha(data["_smoke_summary"])
        data["_smoke_passed"] = result["status"] == "PASS" and not result["errors"]
    return result


def _assert_smoke(data):
    path = data.get("_smoke_summary")
    if not data.get("_smoke_passed") or path is None or not path.is_file():
        raise ValueError("Real M4 TRAIN mini-smoke including native save/reload must PASS first")
    if _sha(path) != data.get("_smoke_summary_sha"):
        raise ValueError("Smoke evidence was changed")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("status") != "PASS" or summary.get("input_digest") != _digest(data["source_sha256"]):
        raise ValueError("Smoke evidence does not certify the current frozen inputs")


def create_run(data, plan):
    """Create exclusive official run directories and freeze protocol before fit."""
    _assert_inputs(data)
    _assert_smoke(data)
    _assert_plan(plan)
    if plan["input_digest"] != _digest(data["source_sha256"]):
        raise ValueError("The plan belongs to another source snapshot")
    run_id = _run_id()
    result_dir = data["root"] / "results" / "M4" / run_id
    model_dir = data["root"] / "models" / "M4" / run_id
    result_dir.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=False)
    frozen_plan = json.loads(_json(plan))
    _write_json(result_dir / "plan.json", frozen_plan)
    _write_json(result_dir / "provenance.json", {**data["provenance"], "summary": data["summary"],
                                                "smoke": data["_smoke_result"], "created_at": _now()})
    run = {"run_id": run_id, "result_dir": result_dir, "model_dir": model_dir,
           "plan_digest": plan["digest"], "plan": frozen_plan, "status": "CREATED",
           "_frozen_files": {name: _sha(result_dir / name) for name in ("plan.json", "provenance.json")}}
    _log(result_dir / "training.log", f"CREATED: frozen six-model protocol {plan['digest']}; no TEST evaluation yet")
    return run


def _assert_run(data, plan, run):
    _assert_inputs(data)
    _assert_smoke(data)
    _assert_plan(plan)
    if run["plan_digest"] != plan["digest"] or plan["input_digest"] != _digest(data["source_sha256"]):
        raise ValueError("Run/plan/input snapshot differs")
    if run["result_dir"] != data["root"] / "results" / "M4" / run["run_id"]:
        raise ValueError("Unexpected official results directory")
    if run["model_dir"] != data["root"] / "models" / "M4" / run["run_id"]:
        raise ValueError("Unexpected official model directory")
    for name, digest in run["_frozen_files"].items():
        if _sha(run["result_dir"] / name) != digest:
            raise ValueError(f"Frozen pre-fit protocol file changed: {name}")


def select_all(data, plan, run):
    """Fit all six TRAIN-only CVs and persist/reload each before permitting TEST."""
    _assert_run(data, plan, run)
    if run["status"] != "CREATED":
        raise ValueError("Selection can start only once in a fresh official run")
    directory, logfile = run["result_dir"], run["result_dir"] / "training.log"
    _write_json(directory / "selection_started.json", {"started_at": _now(), "plan_digest": plan["digest"]})
    run["status"] = "SELECTING"
    selection = {"status": "SELECTING", "run_id": run["run_id"], "plan_digest": plan["digest"], "experiments": {}}
    loaded_models = {}
    current = None
    try:
        for item in plan["experiments"]:
            current = item["name"]
            _assert_run(data, plan, run)
            columns, train = item["feature_cols"], data["train"][item["feature_set"]]
            cv = build_cross_validator(item["model"], columns, seed=data["seed"], num_folds=3,
                                       smoke=False, fold_col="cv_fold")
            if _grid(cv) != item["grid"]:
                raise ValueError(f"{current}: factory grid changed after the plan was frozen")
            _log(logfile, f"SELECT {current}: CV3 candidates={len(item['grid'])}; TRAIN only")
            started = perf_counter()
            fitted = cv.fit(train)
            elapsed = perf_counter() - started
            scores = [float(v) for v in fitted.avgMetrics]
            if len(scores) != item["candidates"] or not all(math.isfinite(v) and 0 <= v <= 1 for v in scores):
                raise ValueError(f"{current}: invalid CV scores {scores}")
            best_index = max(range(len(scores)), key=scores.__getitem__)
            best = fitted.bestModel
            _validate_pipeline(best, columns, item["model"])
            for parameter, expected in item["grid"][best_index].items():
                if best.stages[-1].getOrDefault(best.stages[-1].getParam(parameter)) != expected:
                    raise ValueError(f"{current}: selected pipeline parameters differ from the best CV index")
            _assert_inputs(data)
            _log(logfile, f"PERSIST {current}: built-in save/load and real TRAIN reference comparison")
            model_path = run["model_dir"] / current
            loaded, persistence = _save_reload(best, model_path, _reference(train), columns, item["model"])
            loaded_models[current] = loaded
            record = {"name": current, "feature_set": item["feature_set"], "model": item["model"],
                      "feature_cols": columns, "grid": item["grid"], "cv_scores": scores,
                      "best_index": best_index, "cv_f1_fake": scores[best_index], "train_time_s": elapsed,
                      "params": _parameters(loaded)[-1]["params"], "pipeline_parameters": _parameters(loaded),
                      "model_path": str(model_path), "persistence": persistence, "selection_scope": "TRAIN_CV_ONLY"}
            _write_json(directory / f"selection_{current}.json", record)
            selection["experiments"][current] = record
            _log(logfile, f"SELECTED {current}: CV F1_fake={scores[best_index]:.6f}; train/CV/refit={elapsed:.2f}s")
        if tuple(selection["experiments"]) != NAMES:
            raise ValueError("Not all six classifiers were selected")
        _assert_run(data, plan, run)
        selection.update({"status": "SELECTED_ALL_6", "finished_at": _now()})
        marker = directory / "selection_complete.json"
        _write_json(marker, selection)
        selection["_marker"] = marker
        selection["_marker_sha"] = _sha(marker)
        selection["_models"] = loaded_models
        run["status"] = "SELECTED_ALL_6"
        _log(logfile, "SELECTED_ALL_6: every hyperparameter is frozen; TEST evaluation is now permitted")
        return selection
    except Exception as exc:
        run["status"] = "FAIL_SELECTION"
        failure = {"status": "FAIL", "phase": "TRAIN_SELECTION_NO_TEST_EVALUATION", "experiment": current,
                   "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                   "completed": list(selection["experiments"]), "finished_at": _now()}
        _write_json(directory / "selection_failure.json", failure)
        _log(logfile, "FAIL SELECTION: " + failure["error"] + "\n" + failure["traceback"])
        raise


def _plot_official(metrics, output, title):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    figure = Figure(figsize=(5.8, 4.8), tight_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    image = axes.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axes, label="Accounts")
    axes.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Genuine (0)", "Fake (1)"],
             yticklabels=["Genuine (0)", "Fake (1)"], xlabel="Predicted label", ylabel="True label", title=title)
    threshold = max(value for row in matrix for value in row) / 2.0
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            axes.text(column, row, f"{value:,}", ha="center", va="center",
                      color="white" if value > threshold else "black", fontsize=13)
    buffer = BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=160)
        with output.open("xb") as stream:
            stream.write(buffer.getvalue())
    finally:
        figure.clear()
        buffer.close()


def _write_official_csv(rows, path):
    if len(rows) != 6 or {(r["model"], r["feature_set"]) for r in rows} != {
            (model, feature_set) for model in ("LR", "DT", "RF") for feature_set in ("A", "B")}:
        raise ValueError("Official results require exactly the six unique model/feature pairs")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESULT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if set(row) != set(RESULT_COLUMNS):
            raise ValueError("Official result columns differ from the nine-column contract")
        result = dict(row)
        result["params"] = _json(result["params"])
        for name in RESULT_COLUMNS[3:]:
            value = float(result[name])
            if not math.isfinite(value) or (value < 0 if name == "train_time_s" else not 0 <= value <= 1):
                raise ValueError(f"Invalid official metric {name}={value}")
        writer.writerow(result)
    with path.open("xb") as stream:
        stream.write(buffer.getvalue().encode("utf-8"))


def evaluate_test(data, selection, run):
    """Evaluate the shared holdout only after all six selections are certified."""
    _assert_run(data, run["plan"], run)
    if (run["status"] != "SELECTED_ALL_6" or selection.get("status") != "SELECTED_ALL_6"
            or tuple(selection.get("experiments", {})) != NAMES
            or selection.get("run_id") != run["run_id"] or selection.get("plan_digest") != run["plan_digest"]):
        raise ValueError("TEST is locked until the unchanged six-model selection completes")
    marker = selection.get("_marker")
    if marker is None or _sha(marker) != selection.get("_marker_sha"):
        raise ValueError("The six-model selection marker is missing or changed")
    public_selection = {key: value for key, value in selection.items() if not key.startswith("_")}
    if json.loads(marker.read_text(encoding="utf-8")) != public_selection:
        raise ValueError("In-memory selected parameters differ from the frozen selection marker")
    for name, record in selection["experiments"].items():
        path = Path(record["model_path"])
        if path != run["model_dir"] / name or _model_inventory(path) != record["persistence"]["files_sha256"]:
            raise ValueError(f"{name}: saved model artifacts changed after selection")
    directory, logfile = run["result_dir"], run["result_dir"] / "training.log"
    _write_json(directory / "evaluation_started.json", {"started_at": _now(), "plan_digest": run["plan_digest"],
                                                        "selection_sha256": selection["_marker_sha"]})
    run["status"] = "EVALUATING_TEST"
    rows, details = [], {}
    current = None
    try:
        for current in NAMES:
            _assert_inputs(data)
            record = selection["experiments"][current]
            # Reload the certified on-disk model so metrics describe the saved artifact.
            model = PipelineModel.load(Path(record["model_path"]).as_uri())
            _validate_pipeline(model, record["feature_cols"], record["model"])
            prediction = None
            try:
                _log(logfile, f"TEST {current}: selected/saved parameters frozen; shared2040-account holdout")
                prediction = model.transform(data["test"][record["feature_set"]]).cache()
                vectors = _vector_check(prediction, record["feature_cols"], 2040)
                metrics = evaluate_binary(prediction)
                if metrics["n_test"] != 2040:
                    raise ValueError("A classifier dropped official holdout rows")
                if metrics["tn"] + metrics["fp"] != data["summary"]["test_labels"]["0"] or metrics["fn"] + metrics["tp"] != data["summary"]["test_labels"]["1"]:
                    raise ValueError("Confusion true-class counts differ from the locked holdout")
                row = {"feature_set": record["feature_set"], "model": record["model"], "params": record["params"],
                       **{key: metrics[key] for key in ("accuracy", "precision_fake", "recall_fake", "f1_fake", "auc")},
                       "train_time_s": record["train_time_s"]}
                rows.append(row)
                details[current] = {"metrics": metrics, "vectors": vectors, "model_path": record["model_path"]}
                _write_json(directory / f"test_{current}.json", details[current])
                _plot_official(metrics, directory / f"{current}_confusion.png", f"M4 {record['model']} — set {record['feature_set']}")
                _log(logfile, f"TEST {current}: accuracy={metrics['accuracy']:.6f} F1_fake={metrics['f1_fake']:.6f} AUC={metrics['auc']:.6f}")
            finally:
                if prediction is not None:
                    prediction.unpersist()
        _assert_run(data, run["plan"], run)
        _write_official_csv(rows, directory / "results.csv")
        _write_json(directory / "evaluation_complete.json", {"status": "PASS", "finished_at": _now(),
                    "plan_digest": run["plan_digest"], "results_sha256": _sha(directory / "results.csv"),
                    "rows": rows, "details": details, "selection_sha256": selection["_marker_sha"]})
        run["status"] = "PASS"
        _log(logfile, "PASS: official6-row results.csv and six heldout confusion matrices written; no retuning on TEST")
        return rows
    except Exception as exc:
        run["status"] = "FAIL_TEST"
        failure = {"status": "FAIL", "phase": "HOLDOUT_EVALUATION", "experiment": current,
                   "completed": list(details), "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(), "finished_at": _now()}
        _write_json(directory / "evaluation_failure.json", failure)
        _log(logfile, "FAIL TEST: " + failure["error"] + "\n" + failure["traceback"])
        raise


def close_data(data):
    """Release only this loader's cached frames; caller owns the SparkSession."""
    errors = []
    for frame in reversed(data.get("_cached", [])):
        try:
            frame.unpersist()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    data["_cached"] = []
    data["_close_errors"] = errors
    if errors:
        print("M4 cache cleanup errors: " + "; ".join(errors), flush=True)
