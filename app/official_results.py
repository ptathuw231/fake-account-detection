"""Read and verify the real locked M4 results without starting Spark.

``checksum_verified`` certifies saved artifacts, not a loaded inference model.
This module never fits, loads a PipelineModel, predicts, or recomputes TEST AUC.
The caller can cache the returned data using ``summary_signature(root)``.
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from src.inference import FEATURE_COLS, LOCKED_FILES, MODEL_RUN_ID
from src.handover_integrity import HISTORICAL_NOTEBOOK, resolve_historical_source


NAMES = ("LR_A", "DT_A", "RF_A", "LR_B", "DT_B", "RF_B")
METRICS = ("accuracy", "precision_fake", "recall_fake", "f1_fake", "auc")
RESULT_COLUMNS = ("feature_set", "model", "params", *METRICS, "train_time_s")
RUN_RELATIVE = f"results/M4/{MODEL_RUN_ID}"
MANIFEST_RELATIVE = f"{RUN_RELATIVE}/handover_manifest.json"
MANIFEST_SHA256 = "787302e31207142249f533703068ed5faf52d8d6dbd7412b91bd677fb78c31a4"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("Chưa thể xác minh kết quả chính thức: " + message)


def _path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    _require(path.is_relative_to(root), f"đường dẫn artifact không an toàn: {relative}")
    return path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(root: Path, relative: str):
    return json.loads(_path(root, relative).read_text(encoding="utf-8-sig"))


def _digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest(root: Path) -> dict:
    path = _path(root, MANIFEST_RELATIVE)
    _require(path.is_file(), "thiếu manifest bàn giao M4; giữ nguyên cấu trúc gói bàn giao.")
    _require(_sha(path) == MANIFEST_SHA256, "manifest bàn giao M4 đã thay đổi checksum.")
    manifest = _read(root, MANIFEST_RELATIVE)
    _require(manifest.get("status") == "PASS" and manifest.get("run_id") == MODEL_RUN_ID
             and manifest.get("models") == list(NAMES) and manifest.get("primary_model") == "RF_B"
             and manifest.get("test_evaluations_each") == 1,
             "manifest không xác nhận đúng sáu mô hình và một lần đánh giá TEST.")
    _require(isinstance(manifest.get("files_sha256"), dict)
             and len(manifest["files_sha256"]) == 235, "manifest thiếu danh sách 235 file gốc.")
    return manifest


def _signature(root: Path) -> tuple[tuple[str, int, int], ...]:
    manifest = _manifest(root)
    relatives = set(manifest["files_sha256"]) | {MANIFEST_RELATIVE}
    # Notebook 04 can contain new explanations/outputs. Keep both its live
    # state and the exact historical training snapshot in the cache key.
    if (root / HISTORICAL_NOTEBOOK).exists():
        relatives.add(HISTORICAL_NOTEBOOK)
    relatives.update(f"{RUN_RELATIVE}/{name}" for name in LOCKED_FILES)
    relatives.update(f"{RUN_RELATIVE}/{name}" for name in (
        "results.csv", "evaluation_complete.json", "evaluation_started.json",
        "selection_started.json", "main_selection_policy.json",
    ))
    # Include new unexpected native model files as well, so an added file
    # invalidates the UI cache before exact inventory verification runs again.
    model_root = root / "models" / "M4" / MODEL_RUN_ID
    relatives.update(path.relative_to(root).as_posix()
                     for path in model_root.rglob("*") if path.is_file())
    rows = []
    for relative in sorted(relatives):
        path = _path(root, relative)
        _require(path.is_file(), f"thiếu file {relative}; chưa thể hiển thị metric đã xác minh.")
        stat = path.stat()
        rows.append((relative, stat.st_mtime_ns, stat.st_size))
    return tuple(rows)


def summary_signature(root: Path) -> tuple[tuple[str, int, int], ...]:
    """Cheap hashable cache key over official evidence, never UI source files.

    The pinned manifest itself is checked, then size/mtime are collected for
    the 235 original files and critical evidence. Missing files fail clearly.
    Full SHA checks happen inside load_official_summary when this key changes.
    """
    try:
        return _signature(Path(root).resolve())
    except RuntimeError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Không đọc được danh sách artifact M4. Kiểm tra gói bàn giao và quyền đọc file.") from exc


def _number(value, name: str, probability: bool = True) -> float:
    _require(not isinstance(value, bool), f"{name} không phải số hợp lệ.")
    number = float(value)
    _require(math.isfinite(number) and (0 <= number <= 1 if probability else number >= 0),
             f"{name} không hữu hạn hoặc nằm ngoài miền hợp lệ.")
    return number


def _same(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def _load(root: Path) -> dict:
    before = _signature(root)
    manifest = _manifest(root)
    hashes = {}
    archived_sources = {}
    for relative, expected in manifest["files_sha256"].items():
        proof = resolve_historical_source(root, relative, expected)
        if proof != _path(root, relative):
            archived_sources[relative] = proof.relative_to(root).as_posix()
        actual = _sha(proof)
        _require(actual == expected, f"checksum không khớp: {relative}.")
        hashes[relative] = actual
    for name, expected in LOCKED_FILES.items():
        relative = f"{RUN_RELATIVE}/{name}"
        _require((hashes[relative] if relative in hashes else _sha(_path(root, relative))) == expected,
                 f"bằng chứng đã khóa thay đổi: {name}.")
    read = lambda name: _read(root, f"{RUN_RELATIVE}/{name}")
    plan, selection, primary, provenance = (read(name) for name in (
        "plan.json", "selection_complete.json", "primary_model_locked.json", "provenance.json"))
    evaluation, policy = read("evaluation_complete.json"), read("main_selection_policy.json")
    evaluation_started, selection_started = read("evaluation_started.json"), read("selection_started.json")
    body = {key: value for key, value in plan.items() if key not in ("digest", "json", "cv_estimators")}
    _require(_digest(body) == plan.get("digest") and plan.get("num_folds") == 3
             and plan.get("seed") == 42 and plan.get("selection_metric") == "f1_fake"
             and plan.get("selection_metric_label") == 1
             and tuple(item["name"] for item in plan["experiments"]) == NAMES,
             "kế hoạch chính thức không khớp CV 3-fold/F1_fake/seed 42.")
    marker_hash = hashes[f"{RUN_RELATIVE}/selection_complete.json"]
    _require(selection.get("status") == "SELECTED_ALL_6"
             and selection.get("run_id") == MODEL_RUN_ID
             and set(selection.get("experiments", {})) == set(NAMES), "chưa có đủ sáu mô hình đã chọn.")
    _require(all(item.get("plan_digest") == plan["digest"] for item in
                 (selection, primary, evaluation, policy)), "digest kế hoạch không nhất quán.")
    _require(primary.get("selection_sha256") == marker_hash
             and evaluation.get("selection_sha256") == marker_hash
             and evaluation_started.get("selection_sha256") == marker_hash,
             "dấu khóa lựa chọn mô hình không khớp checksum.")
    _require(evaluation.get("status") == "PASS"
             and evaluation.get("results_sha256") == hashes[f"{RUN_RELATIVE}/results.csv"],
             "TEST hoặc checksum bảng kết quả chưa được xác minh.")
    _require(_digest(provenance["source_sha256"]) == plan["input_digest"],
             "nguồn dữ liệu không khớp kế hoạch đã khóa.")
    for relative, expected in provenance["source_sha256"].items():
        _require((hashes[relative] if relative in hashes else _sha(_path(root, relative))) == expected,
                 f"nguồn/split/code chính thức thay đổi: {relative}.")
    summary = provenance["summary"]
    accounts = int(summary["datasets"]["accounts"]["rows"])
    train, test = int(summary["train"]), int(summary["test"])
    _require((accounts, train, test) == (10197, 8157, 2040)
             and summary["split"].get("passed") is True
             and not any(summary["split"][key] for key in ("overlap", "missing", "extra", "group_mismatch")),
             "số tài khoản hoặc split M4 đã thay đổi.")
    _require(summary["datasets"]["accounts"]["labels"] == {"0": 1083, "1": 9114},
             "phân bố nhãn nguồn không khớp M4.")
    expected_grids = {
        "LR": [{"regParam": value} for value in (0.0, 0.01, 0.1)],
        "DT": [{"maxDepth": value} for value in (5, 10)],
        "RF": [{"numTrees": trees, "maxDepth": depth} for trees in (50, 100) for depth in (5, 10)],
    }
    native_files = 0
    for item in plan["experiments"]:
        name, model = item["name"], item["model"]
        record = selection["experiments"][name]
        _require(read(f"selection_{name}.json") == record, f"bản lựa chọn riêng của {name} không khớp.")
        _require(record["grid"] == item["grid"] == expected_grids[model]
                 and record["selection_scope"] == "TRAIN_CV_ONLY"
                 and record["feature_cols"] == list(FEATURE_COLS[:12] if item["feature_set"] == "A" else FEATURE_COLS),
                 f"grid hoặc whitelist đặc trưng của {name} đã thay đổi.")
        scores = [_number(value, f"CV {name}") for value in record["cv_scores"]]
        _require(len(scores) == len(item["grid"]), f"{name} thiếu điểm CV.")
        best = max(range(len(scores)), key=scores.__getitem__)
        _require(record["best_index"] == best and _same(record["cv_f1_fake"], scores[best])
                 and all(record["params"][key] == value for key, value in item["grid"][best].items()),
                 f"{name} không dùng tham số có điểm CV cao nhất.")
        persistence = record["persistence"]
        predictions = persistence["predictions"]
        _require(persistence.get("status") == "PASS" and persistence.get("rows") == 60
                 and persistence["parameters"].get("status") == "PASS"
                 and not persistence["parameters"].get("differences")
                 and predictions.get("status") == "PASS"
                 and predictions["comparison"]["matched"] == 60
                 and not any(predictions["comparison"][key] for key in ("prediction", "raw", "probability")),
                 f"save/load của {name} chưa PASS trên 60 tham chiếu TRAIN.")
        model_relative = f"models/M4/{MODEL_RUN_ID}/{name}"
        model_path = _path(root, model_relative)
        inventory = {}
        for path in model_path.rglob("*"):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                inventory[path.relative_to(model_path).as_posix()] = hashes[relative] if relative in hashes else _sha(path)
        _require(inventory and inventory == persistence["files_sha256"],
                 f"file mô hình {name} thiếu hoặc không khớp checksum.")
        native_files += len(inventory)
    _require(native_files == 168, "bộ artifact gốc không đủ 168 file của sáu mô hình.")
    choice = max(NAMES, key=lambda name: selection["experiments"][name]["cv_f1_fake"])
    chosen = selection["experiments"][choice]
    _require(choice == primary.get("name") == "RF_B"
             and primary.get("status") == "LOCKED_BEFORE_TEST"
             and primary.get("selection_scope") == "TRAIN_CV_ONLY"
             and primary.get("params") == chosen["params"]
             and _same(primary.get("cv_f1_fake"), chosen["cv_f1_fake"])
             and policy.get("metric") == "cv_f1_fake" and policy.get("direction") == "maximize"
             and policy.get("experiment_order") == list(NAMES), "mô hình chính không khớp lựa chọn chỉ từ CV TRAIN.")
    times = [policy["frozen_at"], selection_started["started_at"], selection["finished_at"],
             primary["locked_at"], evaluation_started["started_at"], evaluation["finished_at"]]
    parsed = [datetime.fromisoformat(value) for value in times]
    _require(all(left <= right for left, right in zip(parsed, parsed[1:])),
             "thời điểm khóa sáu mô hình/mô hình chính không đứng trước đánh giá TEST.")
    with _path(root, f"{RUN_RELATIVE}/results.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _require(reader.fieldnames == list(RESULT_COLUMNS), "results.csv không đúng chín cột hợp đồng.")
        rows = list(reader)
    _require(len(rows) == 6 and {f"{row['model']}_{row['feature_set']}" for row in rows} == set(NAMES),
             "results.csv không có đúng sáu thí nghiệm.")
    evaluations = {f"{row['model']}_{row['feature_set']}": row for row in evaluation["rows"]}
    _require(len(evaluations) == 6, "bằng chứng TEST thiếu kết quả của một mô hình.")
    comparison = []
    for name in NAMES:
        record = selection["experiments"][name]
        csv_row = next(row for row in rows if f"{row['model']}_{row['feature_set']}" == name)
        details = read(f"test_{name}.json")
        _require(details == evaluation["details"][name], f"metric JSON của {name} không nhất quán.")
        metrics, frozen_row = details["metrics"], evaluations[name]
        counts = [metrics[key] for key in ("tn", "fp", "fn", "tp")]
        _require(all(type(value) is int and value >= 0 for value in counts)
                 and metrics["n_test"] == sum(counts) == test, f"confusion matrix của {name} sai số dòng TEST.")
        tn, fp, fn, tp = counts
        _require(tn + fp == summary["test_labels"]["0"] and fn + tp == summary["test_labels"]["1"],
                 f"phân bố nhãn TEST của {name} không khớp split đã khóa.")
        precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        derived = {"accuracy": (tn + tp) / test, "precision_fake": precision, "recall_fake": recall,
                   "f1_fake": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
        _require(all(_same(metrics[key], value) for key, value in derived.items()),
                 f"metric của {name} không khớp confusion matrix.")
        _require(json.loads(csv_row["params"]) == frozen_row["params"] == record["params"],
                 f"tham số TEST của {name} không khớp mô hình đã chọn.")
        normalized = {key: _number(csv_row[key], f"{name}.{key}") for key in METRICS}
        _require(all(_same(normalized[key], metrics[key]) and _same(normalized[key], frozen_row[key]) for key in METRICS),
                 f"CSV và JSON metric của {name} không khớp.")
        elapsed = _number(csv_row["train_time_s"], f"{name}.train_time_s", probability=False)
        _require(_same(elapsed, record["train_time_s"]) and _same(elapsed, frozen_row["train_time_s"]),
                 f"thời gian huấn luyện của {name} không nhất quán.")
        comparison.append({"experiment": name, "feature_set": record["feature_set"], "model": record["model"],
                           "cv_f1_fake": float(record["cv_f1_fake"]), **normalized, "train_time_s": elapsed})
    _require(_signature(root) == before, "artifact thay đổi trong lúc đọc; hãy tải lại trang để kiểm tra lại.")
    primary_metrics = evaluation["details"][choice]["metrics"]
    source_paths = {key: f"{RUN_RELATIVE}/{filename}" for key, filename in {
        "results_csv": "results.csv", "plan": "plan.json", "selection": "selection_complete.json",
        "primary": "primary_model_locked.json", "provenance": "provenance.json",
        "evaluation": "evaluation_complete.json", "confusion": "RF_B_confusion.png",
        "manifest": "handover_manifest.json",
    }.items()}
    source_paths.update({"model": f"models/M4/{MODEL_RUN_ID}/{choice}", "report": manifest["report"]})
    return {"run_id": MODEL_RUN_ID, "name": choice,
            "metrics": {key: float(primary_metrics[key]) for key in METRICS},
            "counts": {"accounts": accounts, "train": train, "test": test, "features_B": len(chosen["feature_cols"])},
            "params": dict(chosen["params"]), "comparison": pd.DataFrame(comparison),
            "confusion": [[primary_metrics["tn"], primary_metrics["fp"]], [primary_metrics["fn"], primary_metrics["tp"]]],
            "features": list(chosen["feature_cols"]), "source_paths": source_paths,
            "checksum_verified": True, "model_loaded": False, "cv_f1_fake": float(chosen["cv_f1_fake"]),
            "verification": {"official_files": len(hashes), "native_model_files": native_files,
                             "source_files": len(provenance["source_sha256"]),
                             "archived_source_paths": archived_sources}}


def load_official_summary(root: Path) -> dict:
    """Return only validated real M4 metrics; missing/corrupt evidence fails closed."""
    try:
        return _load(Path(root).resolve())
    except RuntimeError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, csv.Error) as exc:
        raise RuntimeError(
            "Không thể xác minh kết quả M4. Artifact bị thiếu, không đọc được hoặc không đúng cấu trúc; "
            "hãy giữ nguyên gói bàn giao chính thức."
        ) from exc
