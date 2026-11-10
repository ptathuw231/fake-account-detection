"""Exercise real saved RF_B inference, invalid inputs, CLI and Streamlit; no fit."""
from __future__ import annotations
import ast
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN_ID = "20261109_111834_1dc92972"

from src.handover_integrity import resolve_historical_source


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    # Respect the recipient's JDK/Hadoop installation; inference configures PATH.
    os.environ.setdefault("JAVA_HOME", "E:\\")
    os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
    os.environ.update({"PYSPARK_PYTHON": sys.executable, "PYSPARK_DRIVER_PYTHON": sys.executable})
    assert Path(sys.executable).resolve() == (ROOT / ".venv/Scripts/python.exe").resolve()
    token = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    directory = ROOT / "results/M5_demo" / token
    directory.mkdir(parents=True, exist_ok=False)
    print("M5 TEST DIR:", directory, flush=True)
    official = ROOT / "results/M4" / RUN_ID
    protected = json.loads((official / "handover_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    proof_paths = {name: resolve_historical_source(ROOT, name, digest)
                   for name, digest in protected.items()}
    live_notebooks = {name: sha(ROOT / name) for name in (
        "notebooks/03_train_models.ipynb", "notebooks/04_cross_validation.ipynb")}
    data_before = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "data").rglob("*") if p.is_file()}
    summary = {"status": "FAIL", "result_dir": str(directory), "model_run_id": RUN_ID,
               "scope": "REAL_TRAIN_INFERENCE_ONLY_NO_TRAINING_NO_OFFICIAL_TEST_RESCORING",
               "checks": [], "errors": []}
    predictor = None

    def record(name, **details):
        summary["checks"].append({"name": name, "status": "PASS", **details})
        print("PASS:", name, flush=True)

    def reject(name, operation):
        try:
            operation()
        except (ValueError, TypeError, OverflowError) as exc:
            record(name, error=str(exc))
        else:
            raise AssertionError(f"Invalid input accepted: {name}")

    try:
        import numpy as np
        import pandas as pd
        import pyarrow.dataset as ds
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from src.inference import FEATURE_COLS, MAX_BATCH_ROWS, read_feature_csv, validate_features, load_predictor
        for relative in ("src/inference.py", "predict_test.py", "app/app.py"):
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                           and node.func.attr in ("fit", "fitMultiple") for node in ast.walk(tree)), relative
        record("inference_code_contains_no_fit_calls")
        for relative, expected in protected.items():
            assert proof_paths[relative].is_file() and sha(proof_paths[relative]) == expected, relative
        record("original_M4_235_handover_hashes", files=len(protected))
        train = pd.read_csv(ROOT / "data/processed/train_ids.csv", dtype=str)
        files = sorted((ROOT / "data/M4/features_B_final.parquet").glob("*.parquet"))
        real = ds.dataset([str(p) for p in files], format="parquet").to_table().to_pandas()
        real = real.loc[real.id.isin(set(train.id))].sort_values("id")
        selected = real.groupby("group", sort=True).head(3)
        missing = real.loc[real.std_tweet_len.isna()]
        if not selected.std_tweet_len.isna().any() and not missing.empty:
            selected = pd.concat([selected, missing.head(1)], ignore_index=True)
        selected = selected.reset_index(drop=True)
        sample = selected[["id", *FEATURE_COLS]].copy()
        assert set(sample.id).issubset(set(train.id)) and sample.std_tweet_len.isna().any()
        assert set(selected.label.astype(int)) == {0, 1}
        fixture = directory / "valid_B_real_train.csv"
        with fixture.open("x", encoding="utf-8", newline="") as stream:
            sample.to_csv(stream, index=False)
        normalized = validate_features(read_feature_csv(fixture))
        assert normalized.id.tolist() == sample.id.tolist()
        assert list(normalized.columns[:20]) == list(FEATURE_COLS)
        assert len(validate_features(sample[list(reversed(sample.columns))])) == len(sample)
        record("valid_real_Train_CSV_20_features", rows=len(sample), std_null=int(sample.std_tweet_len.isna().sum()),
               ids_sha256=hashlib.sha256(json.dumps(sample.id.tolist()).encode()).hexdigest())
        reject("missing_required_column", lambda: validate_features(sample.drop(columns=[FEATURE_COLS[0]])))
        reject("empty_rows", lambda: validate_features(sample.iloc[:0]))
        reject("duplicate_columns", lambda: validate_features(pd.concat([sample, sample[[FEATURE_COLS[0]]]], axis=1)))
        bad = sample.copy().astype(object); bad.loc[0, FEATURE_COLS[0]] = "khong_phai_so"
        reject("non_numeric", lambda: validate_features(bad))
        infinite = sample.copy(); infinite.loc[0, FEATURE_COLS[0]] = float("inf")
        reject("infinity", lambda: validate_features(infinite))
        flag = sample.copy(); flag.loc[0, "std_tweet_len_missing"] = 1 - flag.loc[0, "std_tweet_len_missing"]
        reject("contradictory_missing_flag", lambda: validate_features(flag))
        reject("metadata_leak_column", lambda: validate_features(sample.assign(class_weight=1.0)))
        reject("unknown_extra_column", lambda: validate_features(sample.assign(account_url="https://example.invalid/account")))
        blank = sample.iloc[:1].copy(); blank.loc[:, list(FEATURE_COLS[:-1])] = np.nan
        blank.loc[:, "std_tweet_len_missing"] = 1
        reject("all_features_missing", lambda: validate_features(blank))
        reject("oversized_batch", lambda: validate_features(pd.concat([sample.iloc[:1]] * (MAX_BATCH_ROWS + 1), ignore_index=True)))
        duplicate_csv = (",".join([*FEATURE_COLS, FEATURE_COLS[0]]) + "\n").encode()
        reject("CSV_duplicate_header", lambda: read_feature_csv(duplicate_csv))
        reject("CSV_header_only", lambda: read_feature_csv((",".join(FEATURE_COLS) + "\n").encode()))
        reject("CSV_wrong_row_width", lambda: read_feature_csv((",".join(FEATURE_COLS) + "\n" + ",".join(["1"] * 21)).encode()))

        cli_output = ROOT / "results/demo" / ("M5_test_" + token) / "predictions.csv"
        def cli(arguments, logname):
            with (directory / logname).open("x", encoding="utf-8") as log:
                return subprocess.run([sys.executable, str(ROOT / "predict_test.py"), *arguments],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=180)
        valid = cli(["--input", str(fixture), "--output", str(cli_output)], "cli_valid.log")
        assert valid.returncode == 0, (directory / "cli_valid.log").read_text(encoding="utf-8")
        cli_result = pd.read_csv(cli_output, dtype={"id": str})
        assert len(cli_result) == len(sample) and cli_result.id.tolist() == sample.id.tolist()
        record("CLI_real_saved_model_predictions", rows=len(cli_result), output=str(cli_output))
        existing_sha = sha(cli_output)
        exists = cli(["--input", str(fixture), "--output", str(cli_output)], "cli_existing_output.log")
        assert exists.returncode != 0 and sha(cli_output) == existing_sha
        record("CLI_refuses_overwrite")
        forbidden = official / "forbidden_demo_output.csv"
        guard = cli(["--input", str(fixture), "--output", str(forbidden)], "cli_protected_path.log")
        assert guard.returncode != 0 and not forbidden.exists()
        record("CLI_protects_official_result_directory")
        bad_file = directory / "invalid_missing_column.csv"
        with bad_file.open("x", encoding="utf-8", newline="") as stream:
            sample.drop(columns=[FEATURE_COLS[0]]).to_csv(stream, index=False)
        bad_output = cli_output.parent / "invalid_should_not_exist.csv"
        invalid_cli = cli(["--input", str(bad_file), "--output", str(bad_output)], "cli_invalid.log")
        assert invalid_cli.returncode != 0 and not bad_output.exists()
        record("CLI_rejects_invalid_input_without_output")

        predictor = load_predictor(ROOT)
        predicted = predictor.predict(sample)
        assert predicted.row_index.tolist() == list(range(1, len(sample) + 1))
        assert predicted.id.tolist() == sample.id.tolist()
        assert predicted.prediction.tolist() == cli_result.prediction.tolist()
        assert np.allclose(predicted.probability_fake, cli_result.probability_fake, atol=1e-12, rtol=1e-10)
        from pyspark.ml import PipelineModel
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import SparkSession
        from pyspark.sql.types import StructType, StructField, LongType, DoubleType
        spark = SparkSession.getActiveSession() or SparkSession._instantiatedSession
        saved = PipelineModel.load((ROOT / "models/M4" / RUN_ID / "RF_B").as_uri())
        rows = [(index, *[None if pd.isna(x) else float(x) for x in values])
                for index, values in enumerate(normalized[list(FEATURE_COLS)].itertuples(index=False, name=None), 1)]
        schema = StructType([StructField("row_index", LongType(), False)] + [StructField(c, DoubleType(), True) for c in FEATURE_COLS])
        direct = (saved.transform(spark.createDataFrame(rows, schema)).select("row_index", "prediction",
                  vector_to_array("probability").alias("probability"), "__tv2_imputed_std_tweet_len")
                  .orderBy("row_index").collect())
        median = float(saved.stages[0].surrogateDF.first()["std_tweet_len"])
        assert math.isfinite(median)
        for index, row in enumerate(direct):
            assert row.prediction == predicted.iloc[index].prediction
            assert np.allclose(row.probability, [predicted.iloc[index].probability_real, predicted.iloc[index].probability_fake], atol=1e-12, rtol=1e-10)
            if pd.isna(sample.iloc[index].std_tweet_len):
                assert row["__tv2_imputed_std_tweet_len"] == median
        record("API_matches_direct_PipelineModel_and_CLI", rows=len(sample), loaded_median_std=median)
        summary["runtime"] = {"python": sys.version.split()[0], "spark": spark.version, "streamlit": st.__version__,
                              "java": spark.sparkContext._jvm.java.lang.System.getProperty("java.version")}

        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=180).run()
        assert not app.exception
        app.radio(key="demo_page").set_value("Dự đoán tài khoản").run()
        assert not app.exception
        assert len(app.text_input) == 19
        app.button(key="demo_predict_manual").click().run()
        assert app.error and not app.exception
        record("Streamlit_empty_manual_form_rejected")
        first = sample.iloc[0]
        for column in FEATURE_COLS[:-1]:
            app.text_input(key="feature_" + column).set_value("" if pd.isna(first[column]) else str(first[column]))
        app.button(key="demo_predict_manual").click().run()
        assert not app.exception and not app.error
        manual_result = app.session_state["demo_manual_result"]["frame"]
        assert len(manual_result) == 1 and manual_result.iloc[0].prediction == predicted.iloc[0].prediction
        record("Streamlit_manual_real_prediction")
        app.text_input(key="feature_" + FEATURE_COLS[0]).set_value("abc")
        app.button(key="demo_predict_manual").click().run()
        assert app.error and not app.exception and "demo_manual_result" not in app.session_state
        record("Streamlit_invalid_manual_clears_old_prediction")
        app.file_uploader(key="demo_csv_upload").set_value(("real_train_B.csv", fixture.read_bytes(), "text/csv"))
        app.button(key="demo_predict_csv").click().run()
        assert not app.exception and not app.error
        uploaded_result = app.session_state["demo_csv_result"]["frame"]
        assert len(uploaded_result) == len(sample) and uploaded_result.prediction.tolist() == predicted.prediction.tolist()
        record("Streamlit_uploaded_real_CSV_prediction", rows=len(sample))
        app.file_uploader(key="demo_csv_upload").set_value(("bad.csv", bad_file.read_bytes(), "text/csv"))
        app.button(key="demo_predict_csv").click().run()
        assert app.error and not app.exception and "demo_csv_result" not in app.session_state
        record("Streamlit_invalid_CSV_clears_old_prediction")
        st.cache_resource.clear()

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
        with (directory / "streamlit_server.log").open("x", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/app.py",
                "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true",
                "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                deadline = time.monotonic() + 45
                ready = False
                while time.monotonic() < deadline:
                    assert server.poll() is None, "Streamlit server exited prematurely"
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                            ready = response.status == 200 and response.read().strip() == b"ok"
                        if ready:
                            break
                    except OSError:
                        time.sleep(0.5)
                assert ready, "Streamlit health did not become ready"
                with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                    assert response.status == 200 and b"<html" in response.read().lower()
                record("real_Streamlit_server_HTTP_health_and_page", address="127.0.0.1", port=port)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill(); server.wait(timeout=5)
        summary["status"] = "PASS"
    except Exception as exc:
        summary["errors"].append(f"{type(exc).__name__}: {exc}")
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], flush=True)
    finally:
        if predictor is not None:
            try:
                predictor.close()
            except Exception as exc:
                summary["errors"].append("Cleanup: " + str(exc)); summary["status"] = "FAIL"
        changed = [relative for relative, expected in protected.items()
                   if not proof_paths[relative].is_file() or sha(proof_paths[relative]) != expected]
        changed += [relative for relative, expected in live_notebooks.items()
                    if not (ROOT / relative).is_file() or sha(ROOT / relative) != expected]
        current_data = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "data").rglob("*") if p.is_file()}
        summary["preservation"] = {"status": "PASS" if not changed and current_data == data_before else "FAIL",
                                   "official_handover_hashes": len(protected), "data_files": len(data_before),
                                   "current_notebooks_unchanged": not any(name in changed for name in live_notebooks),
                                   "changed_official_files": changed}
        if changed or current_data != data_before:
            summary["status"] = "FAIL"; summary["errors"].append("Official artifacts or data changed")
        summary["finished_at"] = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        write_json(directory / "summary.json", summary)
        print("M5 DEMO SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
