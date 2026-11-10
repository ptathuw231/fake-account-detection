"""Test the four-page dashboard against real TRAIN inputs and saved artifacts.

Run in a fresh project .venv process after deploying the UI. The only outputs
are a new results/UI_redesign/<run-id>/summary.json. Predictions use the actual
saved model through the real UI; no predictor, prediction, or chart is mocked.
Thin observation wrappers call the real Streamlit chart/download functions and
retain the exact data passed to them for assertions.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
from uuid import uuid4


OFFICIAL_RUN = "20261109_111834_1dc92972"
OLD_ZIP = "results/M5_handover/20261109_131242_3b314b41/M5_handover.zip"
OLD_ZIP_SHA = "d06b3f7eac2f0661810f2985bea30cd28d3929b103c8d3122165518705971c6b"
PAGES = ("Tổng quan", "Dự đoán tài khoản", "Phân tích kết quả", "Thông tin mô hình")
RESULT_KEYS = ("demo_latest_result", "demo_csv_result", "demo_manual_result")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spark_started() -> bool:
    module = sys.modules.get("pyspark.context")
    spark_context = getattr(module, "SparkContext", None) if module else None
    return spark_context is not None and (
        getattr(spark_context, "_active_spark_context", None) is not None
        or getattr(spark_context, "_gateway", None) is not None
    )


def _plain(value):
    """Retain chart data without changing what the real renderer receives."""
    if hasattr(value, "columns") and hasattr(value, "to_dict"):
        return value.to_dict(orient="records")
    if isinstance(value, dict):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    if hasattr(value, "item"):
        return value.item()
    return value


def _record_lists(value):
    if isinstance(value, list):
        if value and all(isinstance(row, dict) for row in value):
            yield value
        for child in value:
            yield from _record_lists(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _record_lists(child)


def _numbers(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _numbers(child)
    elif isinstance(value, list):
        for child in value:
            yield from _numbers(child)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        yield float(value)


class ObservedOutput:
    def __init__(self):
        self.charts = []
        self.downloads = []

    def wrap_chart(self, original, name):
        def render(*args, **kwargs):
            data = args[0] if args else next((kwargs[k] for k in ("data", "altair_chart", "option") if k in kwargs), None)
            self.charts.append({"command": name, "key": kwargs.get("key"), "data": _plain(data)})
            return original(*args, **kwargs)
        return render

    def wrap_download(self, original):
        def render(*args, **kwargs):
            data = kwargs.get("data", args[1] if len(args) > 1 else None)
            if kwargs.get("key") == "demo_download_filtered":
                if isinstance(data, str):
                    payload = data.encode("utf-8")
                elif isinstance(data, bytes):
                    payload = data
                elif hasattr(data, "getvalue"):
                    payload = data.getvalue()
                else:
                    raise AssertionError("Filtered CSV download must provide concrete actual CSV bytes")
                self.downloads.append(payload)
            return original(*args, **kwargs)
        return render


def _assert_app(at):
    if at.exception:
        raise AssertionError("Streamlit exception: " + "; ".join(str(item.message) for item in at.exception))


def _go(at, page: str):
    at.get_by_key("demo_page").set_value(page).run()
    _assert_app(at)
    if at.session_state["demo_page"] != page:
        raise AssertionError(f"Navigation did not open {page}")


def _metrics(at):
    values = []
    for metric in at.metric:
        raw = str(metric.value).strip().replace(" ", "")
        try:
            if raw.endswith("%"):
                values.append(float(raw[:-1].replace(",", ".")) / 100)
            else:
                values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def _labels_from_source(path: Path) -> dict:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "OUTPUT_LABELS" for target in node.targets):
            return ast.literal_eval(node.value)
    return {}


def _results_table(at, labels):
    # A read-only dataframe has no widget ID in Streamlit 1.67: key= is
    # registered only when on_select activates selections. Identify the real
    # output by its schema instead of enabling unrelated selection behavior.
    reverse = {value: key for key, value in labels.items()}
    tables = [item.value.rename(columns=reverse) for item in at.dataframe]
    matches = [frame for frame in tables if {"row_index", "prediction", "probability_fake"}.issubset(frame.columns)]
    assert len(matches) == 1, [list(frame.columns) for frame in tables]
    return matches[0]


def run_dashboard_tests(project_root: Path, fixture: Path) -> dict:
    root = Path(project_root).resolve(strict=True)
    fixture = Path(fixture)
    if not fixture.is_absolute():
        fixture = root / fixture
    fixture = fixture.resolve(strict=True)
    if not fixture.is_relative_to(root / "results" / "M5_demo"):
        raise ValueError("Use an existing real TRAIN CSV fixture under results/M5_demo")
    if Path(sys.executable).resolve() != (root / ".venv/Scripts/python.exe").resolve():
        raise RuntimeError("Use the deployed repository's .venv interpreter")
    if _spark_started():
        raise RuntimeError("Run UI checks in a fresh process so cold-load Spark behavior can be verified")
    sys.path.insert(0, str(root))
    # Respect the recipient's JDK/Hadoop installation; inference configures PATH.
    os.environ.setdefault("JAVA_HOME", "E:\\")
    os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
    os.environ.update({"PYSPARK_PYTHON": sys.executable, "PYSPARK_DRIVER_PYTHON": sys.executable})
    token = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    directory = root / "results" / "UI_redesign" / token
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"status": "FAIL", "result_dir": str(directory), "checks": [], "errors": [],
               "scope": "REAL_TRAIN_UI_INFERENCE_NO_FIT_NO_OFFICIAL_TEST_RESCORE", "fixture": str(fixture)}
    official_dir = root / "results" / "M4" / OFFICIAL_RUN
    protected = json.loads((official_dir / "handover_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    from src.handover_integrity import resolve_historical_source
    proof_paths = {name: resolve_historical_source(root, name, digest)
                   for name, digest in protected.items()}
    live_notebooks = {name: _sha(root / name) for name in (
        "notebooks/03_train_models.ipynb", "notebooks/04_cross_validation.ipynb")}
    protected = {**protected, "src/inference.py": _sha(root / "src/inference.py"),
                 "predict_test.py": _sha(root / "predict_test.py")}
    # The historical ZIP is a local migration baseline, not a runtime dependency.
    # When present it must still match its pinned checksum and remain unchanged.
    legacy_zip_present = (root / OLD_ZIP).exists()
    if legacy_zip_present:
        protected[OLD_ZIP] = OLD_ZIP_SHA
    proof_paths.update({name: root / name for name in protected if name not in proof_paths})
    summary["legacy_zip_present"] = legacy_zip_present
    data_before = {path.relative_to(root).as_posix(): _sha(path) for path in (root / "data").rglob("*") if path.is_file()}

    def record(name, **details):
        summary["checks"].append({"name": name, "status": "PASS", **details})
        print("UI PASS:", name, flush=True)

    try:
        import numpy as np
        import pandas as pd
        import pyarrow.dataset as ds
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from src import inference
        from app.official_results import load_official_summary

        assert all(proof_paths[name].is_file() and _sha(proof_paths[name]) == digest
                   for name, digest in protected.items())
        sample = pd.read_csv(fixture, dtype={"id": str}, float_precision="round_trip")
        normalized = inference.validate_features(sample)
        assert "id" in sample and sample.id.is_unique and 1 < len(sample) <= 100
        train = pd.read_csv(root / "data/processed/train_ids.csv", dtype=str)
        assert set(sample.id).issubset(set(train.id))
        files = sorted((root / "data/M4/features_B_final.parquet").glob("*.parquet"))
        actual = ds.dataset([str(path) for path in files], format="parquet").to_table().to_pandas().set_index("id")
        assert np.allclose(sample[list(inference.FEATURE_COLS)].to_numpy(dtype=float),
                           actual.loc[sample.id, list(inference.FEATURE_COLS)].to_numpy(dtype=float),
                           equal_nan=True, atol=1e-12, rtol=1e-12)
        record("fixture_is_existing_real_TRAIN_features", rows=len(sample), fixture_sha256=_sha(fixture))
        official = load_official_summary(root)
        assert official["name"] == "RF_B" and len(official["comparison"]) == 6
        assert official["confusion"] == [[210, 7], [9, 1814]]
        assert sum(sum(row) for row in official["confusion"]) == 2040
        labels = _labels_from_source(root / "app/app.py")
        observed = ObservedOutput()
        with ExitStack() as stack:
            stack.enter_context(patch.object(st, "download_button", observed.wrap_download(st.download_button)))
            for command in ("altair_chart", "echarts_chart", "bar_chart", "line_chart", "vega_lite_chart"):
                original = getattr(st, command, None)
                if original is not None:
                    stack.enter_context(patch.object(st, command, observed.wrap_chart(original, command)))
            at = AppTest.from_file(str(root / "app/app.py"), default_timeout=180).run()
            _assert_app(at)
            assert at.session_state["demo_page"] == "Tổng quan"
            metric_values = _metrics(at)
            for name, expected in official["metrics"].items():
                assert any(abs(value - float(expected)) <= 5.1e-5 for value in metric_values), (name, expected, metric_values)
            record("default_overview_metrics_match_actual_RF_B", metrics=official["metrics"])
            record_sets = [rows for chart in observed.charts for rows in _record_lists(chart["data"])]
            assert any(len(rows) == 6 for rows in record_sets), "No actual six-experiment comparison dataset reached a chart"
            assert any({210.0, 7.0, 9.0, 1814.0}.issubset(set(_numbers(chart["data"]))) for chart in observed.charts), "Confusion chart does not contain the actual four counts"
            record("overview_charts_use_six_experiments_and_actual_confusion", experiments=6, confusion=official["confusion"])
            for page in ("Thông tin mô hình", "Phân tích kết quả", "Dự đoán tài khoản", "Tổng quan"):
                _go(at, page)
                assert not _spark_started(), f"Cold navigation unexpectedly started Spark: {page}"
            record("all_four_pages_cold_navigation_without_Spark")
            _go(at, "Phân tích kết quả")
            assert "demo_latest_result" not in at.session_state
            assert not at.get("download_button")
            assert not at.get("dataframe")
            assert at.info or at.warning
            record("analysis_empty_state_has_no_prediction_table_or_download")

            _go(at, "Dự đoán tài khoản")
            at.button(key="demo_predict_manual").click().run()
            _assert_app(at)
            assert at.error and not _spark_started()
            record("invalid_empty_manual_does_not_start_Spark")

            def submit_csv(payload: bytes, filename="real_TRAIN.csv"):
                _go(at, "Dự đoán tài khoản")
                at.file_uploader(key="demo_csv_upload").set_value((filename, payload, "text/csv"))
                at.button(key="demo_predict_csv").click().run()
                _assert_app(at)

            def assert_empty_results():
                assert all(key not in at.session_state for key in RESULT_KEYS)
                _go(at, "Phân tích kết quả")
                assert not at.get("dataframe") and not at.get("download_button")
                assert at.info or at.warning

            payload = fixture.read_bytes()
            submit_csv(payload)
            assert not at.error
            raw = at.session_state["demo_latest_result"]["frame"].copy()
            assert at.session_state["demo_latest_result"]["mode"] == "csv"
            assert raw.id.tolist() == sample.id.tolist() and len(raw) == len(sample)
            assert raw.prediction.isin([0, 1]).all()
            record("actual_CSV_prediction_becomes_latest_result", rows=len(raw))
            _go(at, "Phân tích kết quả")
            table = _results_table(at, labels)
            assert len(table) == len(raw)
            assert table.row_index.tolist() == raw.row_index.tolist()

            prediction = next(int(label) for label in (0, 1) if 0 < int((raw.prediction == label).sum()) < len(raw))
            label_option = "Tài khoản giả" if prediction == 1 else "Tài khoản thật"
            at.get_by_key("demo_result_label").set_value(label_option).run()
            _assert_app(at)
            expected = raw.loc[raw.prediction == prediction].copy()
            filtered = _results_table(at, labels)
            assert len(filtered) == len(expected) and filtered.row_index.tolist() == expected.row_index.tolist()
            download = pd.read_csv(BytesIO(observed.downloads[-1]), dtype={"id": str}, float_precision="round_trip")
            pd.testing.assert_frame_equal(download, expected.reset_index(drop=True), check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            assert len(at.session_state["demo_latest_result"]["frame"]) == len(raw)
            record("label_filter_table_and_real_download_match_subset", rows=len(expected),
                   download_sha256=hashlib.sha256(observed.downloads[-1]).hexdigest())

            target_id = str(expected.iloc[0].id)
            at.text_input(key="demo_result_search").set_value(target_id).run()
            _assert_app(at)
            expected_search = expected.loc[expected.id.astype(str).str.contains(target_id, regex=False)].copy()
            filtered = _results_table(at, labels)
            assert len(filtered) == len(expected_search) and filtered.row_index.tolist() == expected_search.row_index.tolist()
            download = pd.read_csv(BytesIO(observed.downloads[-1]), dtype={"id": str}, float_precision="round_trip")
            pd.testing.assert_frame_equal(download, expected_search.reset_index(drop=True), check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            record("ID_search_and_download_use_same_subset", rows=len(expected_search))

            # Invalidate real results after navigation, rather than checking only
            # an input-page-local cache. The malformed input is derived from the
            # existing real CSV by removing one required column.
            invalid = sample.drop(columns=[inference.FEATURE_COLS[0]]).to_csv(index=False).encode("utf-8")
            submit_csv(invalid, "missing_required_column.csv")
            assert at.error
            assert_empty_results()
            record("CSV_analysis_back_to_invalid_CSV_clears_all_old_results")

            submit_csv(payload)
            assert not at.error
            first = sample.iloc[0]
            for column in inference.FEATURE_COLS[:-1]:
                value = first[column]
                at.text_input(key="feature_" + column).set_value("" if pd.isna(value) else str(value))
            at.button(key="demo_predict_manual").click().run()
            _assert_app(at)
            assert not at.error
            latest = at.session_state["demo_latest_result"]
            assert latest["mode"] == "manual" and len(latest["frame"]) == 1
            assert latest["frame"].iloc[0].prediction == raw.iloc[0].prediction
            _go(at, "Phân tích kết quả")
            _go(at, "Dự đoán tài khoản")
            at.text_input(key="feature_" + inference.FEATURE_COLS[0]).set_value("khong_phai_so")
            at.button(key="demo_predict_manual").click().run()
            _assert_app(at)
            assert at.error
            assert_empty_results()
            record("CSV_to_manual_latest_and_invalid_manual_clear_cross_mode_results")
        summary["status"] = "PASS"
    except Exception as exc:
        summary["errors"].append(f"{type(exc).__name__}: {exc}")
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], flush=True)
    finally:
        module = sys.modules.get("src.inference")
        predictor = getattr(module, "_CACHE", {}).get(root) if module is not None else None
        if predictor is not None:
            try:
                predictor.close()
            except Exception as exc:
                summary["errors"].append("Predictor cleanup: " + str(exc))
        streamlit = sys.modules.get("streamlit")
        if streamlit is not None:
            streamlit.cache_resource.clear()
        changed = [name for name, digest in protected.items()
                   if not proof_paths[name].is_file() or _sha(proof_paths[name]) != digest]
        changed += [name for name, digest in live_notebooks.items()
                    if not (root / name).is_file() or _sha(root / name) != digest]
        current_data = {path.relative_to(root).as_posix(): _sha(path) for path in (root / "data").rglob("*") if path.is_file()}
        summary["preservation"] = {"status": "PASS" if not changed and current_data == data_before else "FAIL",
                                   "changed_protected": changed, "data_files": len(data_before),
                                   "protected_files": len(protected),
                                   "current_notebooks_unchanged": not any(name in changed for name in live_notebooks),
                                   "old_ZIP_sha256": _sha(root / OLD_ZIP) if legacy_zip_present else None}
        if changed or current_data != data_before:
            summary["errors"].append("Protected backend, CLI, M4 artifacts, old ZIP or source data changed")
        if summary["errors"]:
            summary["status"] = "FAIL"
        summary["finished_at"] = datetime.now(timezone(timedelta(hours=7))).isoformat()
        with (directory / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fixture", type=Path, required=True)
    arguments = parser.parse_args()
    result = run_dashboard_tests(arguments.project_root, arguments.fixture)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
