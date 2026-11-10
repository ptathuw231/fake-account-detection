"""Execute notebook 04's real locked M4 protocol after explicit authorization.

Usage: .venv/Scripts/python.exe scripts/run_official_m4.py --run-official
The shared notebook retains its safe default. All six selections and native
persistence checks must complete before this entry point calls evaluate_test.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(directory):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verify_cv(data, plan):
    from src.models import build_cross_validator, FEATURE_VECTOR_COL, WEIGHT_COL
    from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
    from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
    expected_grids = {
        "LR": [{"regParam": value} for value in (0.0, 0.01, 0.1)],
        "DT": [{"maxDepth": value} for value in (5, 10)],
        "RF": [{"numTrees": trees, "maxDepth": depth} for trees in (50, 100) for depth in (5, 10)],
    }
    records = []
    for experiment in plan["experiments"]:
        name, columns = experiment["model"], experiment["feature_cols"]
        cv = build_cross_validator(name, columns, seed=42, num_folds=3, smoke=False, fold_col="cv_fold")
        evaluator = cv.getEvaluator()
        assert cv.getNumFolds() == 3 and cv.getSeed() == 42 and cv.getFoldCol() == "cv_fold"
        assert cv.getParallelism() == 1 and not cv.getCollectSubModels()
        assert evaluator.getMetricName() == "fMeasureByLabel" and evaluator.getMetricLabel() == 1.0
        assert evaluator.getBeta() == 1.0
        grid = [{param.name: value for param, value in mapping.items()} for mapping in cv.getEstimatorParamMaps()]
        assert grid == experiment["grid"] == expected_grids[name], (experiment["name"], grid)
        assert len(columns) == (12 if experiment["feature_set"] == "A" else 20)
        assert not set(columns).intersection({"id", "group", "label", "cv_fold", WEIGHT_COL})
        stages = cv.getEstimator().getStages()
        assert len(stages) == (4 if name == "LR" else 3)
        assert isinstance(stages[0], Imputer) and stages[0].getStrategy() == "median"
        assert stages[0].getInputCols() == columns
        assert isinstance(stages[1], VectorAssembler)
        assert stages[1].getInputCols() == stages[0].getOutputCols()
        assert stages[1].getOutputCol() == FEATURE_VECTOR_COL and stages[1].getHandleInvalid() == "error"
        assert isinstance(stages[-1], {"LR": LogisticRegression, "DT": DecisionTreeClassifier, "RF": RandomForestClassifier}[name])
        assert stages[-1].getLabelCol() == "label" and stages[-1].getWeightCol() == WEIGHT_COL
        if name == "LR":
            assert isinstance(stages[2], StandardScaler) and stages[2].getWithStd() and not stages[2].getWithMean()
            assert stages[2].getInputCol() == FEATURE_VECTOR_COL
            assert stages[-1].getFeaturesCol() == stages[2].getOutputCol()
            assert stages[-1].getMaxIter() == 100 and not stages[-1].getStandardization()
        else:
            assert not any(isinstance(stage, StandardScaler) for stage in stages)
            assert stages[-1].getFeaturesCol() == FEATURE_VECTOR_COL and stages[-1].getSeed() == 42
        records.append({"name": experiment["name"], "features": len(columns), "grid": grid,
                        "folds": 3, "metric": "f1_fake", "metric_label": 1, "status": "PASS"})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-official", action="store_true", required=True,
                        help="Explicitly authorize six full TRAIN CVs, then locked TEST scoring")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve():
        raise RuntimeError("Use the official checkout's .venv Python")
    if sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("The tested Python runtime is 3.11.9")
    os.environ.update({"JAVA_HOME": "E:\\", "HADOOP_HOME": r"C:\hadoop",
                       "PYSPARK_PYTHON": sys.executable, "PYSPARK_DRIVER_PYTHON": sys.executable,
                       "PYTHONIOENCODING": "utf-8"})
    os.environ["PATH"] = r"C:\hadoop\bin;E:\bin;" + os.environ["PATH"]
    for path in (Path(r"E:\bin\java.exe"), Path(r"C:\hadoop\bin\winutils.exe"), Path(r"C:\hadoop\bin\hadoop.dll")):
        if not path.is_file():
            raise FileNotFoundError(path)
    if git("branch", "--show-current") == "main":
        raise RuntimeError("Use the existing separate TV2 branch")
    baseline = {"data": inventory(ROOT / "data"), "previous_results": inventory(ROOT / "results"),
                "previous_models": inventory(ROOT / "models"),
                "tracked": {name: sha(ROOT / name) for name in git("ls-files").splitlines() if (ROOT / name).is_file()},
                "notebook04": sha(ROOT / "notebooks/04_cross_validation.ipynb"),
                "git_index": git("diff", "--cached", "--name-only")}
    token = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    launch = ROOT / "results/M4_preflight" / token
    launch.mkdir(parents=True, exist_ok=False)
    write_json(launch / "preservation_before.json", baseline)
    print("PREFLIGHT_DIR:", launch, flush=True)
    spark = data = run = None
    phase, failure, cleanup_errors = "PREFLIGHT", None, []
    try:
        import nbformat
        from scripts.run_ml_drafts import create_training_spark
        from src.official_training import (NAMES, load_locked_m4, build_official_plan,
            run_minimal_smoke, create_run, select_all, evaluate_test, close_data)
        notebook = nbformat.read(ROOT / "notebooks/04_cross_validation.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
                assert not cell.outputs and cell.execution_count is None
        for name in ("src/official_training.py", "src/models.py", "src/evaluate.py", "src/splits.py"):
            ast.parse((ROOT / name).read_text(encoding="utf-8"))
        spark = create_training_spark(ROOT, Path("E:/"))
        runtime = {"python": sys.version.split()[0], "spark": spark.version,
                   "java": spark.sparkContext._jvm.java.lang.System.getProperty("java.version"),
                   "hadoop": spark.sparkContext._jvm.org.apache.hadoop.util.VersionInfo.getVersion(),
                   "hadoop_native_loaded": bool(spark.sparkContext._jvm.org.apache.hadoop.util.NativeCodeLoader.isNativeCodeLoaded()),
                   "JAVA_HOME": os.environ["JAVA_HOME"], "HADOOP_HOME": os.environ["HADOOP_HOME"]}
        data = load_locked_m4(spark, ROOT, seed=42)
        plan = build_official_plan(data)
        validations = verify_cv(data, plan)
        assert tuple(item["name"] for item in plan["experiments"]) == NAMES
        write_json(launch / "preflight.json", {"status": "PASS", "runtime": runtime,
                   "summary": data["summary"], "cv": validations, "plan": plan,
                   "class_weights": data["weights"], "finished_at": now()})
        print("PREFLIGHT PASS:", json.dumps(runtime), flush=True)
        print("OFFICIAL GRID:", json.dumps(validations), flush=True)
        phase = "NATIVE_PERSISTENCE_SMOKE"
        smoke = run_minimal_smoke(data)
        if smoke["status"] != "PASS":
            raise RuntimeError(f"Fresh pre-official smoke failed: {smoke['errors']}")
        # Explicit mode is activated ONLY after runtime/data/grid + fresh
        # built-in save/load/prediction verification pass. No guard bypass.
        RUN_OFFICIAL = args.run_official
        assert RUN_OFFICIAL
        run = create_run(data, plan)
        write_json(launch / "official_run.json", {"run_id": run["run_id"],
                   "result_dir": str(run["result_dir"]), "model_dir": str(run["model_dir"]),
                   "RUN_OFFICIAL": RUN_OFFICIAL, "enabled_at": now()})
        policy = {"status": "FROZEN_BEFORE_FIT", "metric": "cv_f1_fake", "label": 1,
                  "direction": "maximize", "tie_breaker": "first experiment in frozen plan",
                  "experiment_order": list(NAMES), "plan_digest": plan["digest"], "frozen_at": now()}
        write_json(run["result_dir"] / "main_selection_policy.json", policy)
        print("OFFICIAL_RUN:", run["run_id"], flush=True)
        print("RESULT_DIR:", run["result_dir"], flush=True)
        print("MODEL_DIR:", run["model_dir"], flush=True)
        phase = "TRAIN_SELECTION"
        selection = select_all(data, plan, run)
        assert selection["status"] == "SELECTED_ALL_6"
        main_name = max(NAMES, key=lambda name: selection["experiments"][name]["cv_f1_fake"])
        main_record = selection["experiments"][main_name]
        primary = {"status": "LOCKED_BEFORE_TEST", "name": main_name,
                   **{key: main_record[key] for key in ("cv_f1_fake", "feature_set", "model", "params")},
                   "plan_digest": plan["digest"], "selection_sha256": selection["_marker_sha"],
                   "selection_scope": "TRAIN_CV_ONLY", "tie_breaker": policy["tie_breaker"], "locked_at": now()}
        write_json(run["result_dir"] / "primary_model_locked.json", primary)
        print("MAIN MODEL LOCKED BEFORE TEST:", main_name, primary["cv_f1_fake"], flush=True)
        phase = "LOCKED_TEST_EVALUATION"
        rows = evaluate_test(data, selection, run)
        assert run["status"] == "PASS" and len(rows) == 6
        phase = "REPORT_AND_FIGURES"
        subprocess.run([sys.executable, str(ROOT / "scripts/summarize_official_m4.py"),
                        "--run-dir", str(run["result_dir"])], cwd=ROOT, check=True)
        phase = "COMPLETE"
    except Exception as exc:
        failure = {"status": "FAIL", "phase": phase, "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(), "finished_at": now(),
                   "result_dir": str(run["result_dir"]) if run else None,
                   "completed_selections": sorted(p.stem.removeprefix("selection_") for p in run["result_dir"].glob("selection_*.json")
                                                  if p.name not in ("selection_started.json", "selection_complete.json", "selection_failure.json")) if run else []}
        write_json(launch / "failure.json", failure)
        print(json.dumps(failure, indent=2), flush=True)
    finally:
        if data is not None:
            try:
                close_data(data)
                cleanup_errors.extend(data.get("_close_errors", []))
            except Exception as exc:
                cleanup_errors.append(str(exc))
        if spark is not None:
            try:
                spark.stop()
            except Exception as exc:
                cleanup_errors.append(str(exc))
        preservation_errors = []
        for section in ("data", "previous_results", "previous_models", "tracked"):
            for relative, expected in baseline[section].items():
                path = ROOT / relative
                if not path.is_file() or sha(path) != expected:
                    preservation_errors.append(f"{section}: {relative}")
        if inventory(ROOT / "data") != baseline["data"]:
            preservation_errors.append("Data file inventory changed")
        if sha(ROOT / "notebooks/04_cross_validation.ipynb") != baseline["notebook04"]:
            preservation_errors.append("Notebook04 changed")
        if git("diff", "--cached", "--name-only") != baseline["git_index"]:
            preservation_errors.append("Git index changed")
        preservation = {"status": "PASS" if not preservation_errors else "FAIL",
                        "verified_counts": {key: len(baseline[key]) for key in ("data", "previous_results", "previous_models", "tracked")},
                        "errors": preservation_errors, "finished_at": now()}
        write_json(launch / "preservation_after.json", preservation)
        final = {"status": "PASS" if phase == "COMPLETE" and failure is None and not cleanup_errors and not preservation_errors else "FAIL",
                 "phase": phase, "run_id": run["run_id"] if run else None,
                 "result_dir": str(run["result_dir"]) if run else None,
                 "model_dir": str(run["model_dir"]) if run else None,
                 "failure": failure, "preservation": preservation, "cleanup_errors": cleanup_errors, "finished_at": now()}
        write_json(launch / "execution_summary.json", final)
        print("OFFICIAL EXECUTION SUMMARY:", json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    return 0 if final["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
