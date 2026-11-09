"""Validate and summarize a completed M4 run without Spark or model execution.

Usage: python scripts/summarize_official_m4.py --run-dir results/M4/<run_id>
The six-row results.csv and all training artifacts remain read-only. New M5
artifacts are written exclusively to a new directory beneath that run.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys


COLUMNS = ("feature_set", "model", "params", "accuracy", "precision_fake", "recall_fake", "f1_fake", "auc", "train_time_s")
METRICS = ("accuracy", "precision_fake", "recall_fake", "f1_fake", "auc")
NAMES = ("LR_A", "DT_A", "RF_A", "LR_B", "DT_B", "RF_B")
TIE_BREAKER = "first experiment in frozen plan"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text):
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def number(value, name, metric=True):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    result = float(value)
    if not math.isfinite(result) or (not 0 <= result <= 1 if metric else result < 0):
        raise ValueError(f"Invalid {name}: {value}")
    return result


def close(left, right):
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"Evidence timestamp has no timezone: {value}")
    return parsed


def new_bytes(path, content):
    with Path(path).open("xb") as stream:
        stream.write(content)


def new_json(path, value):
    new_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))


class Evidence:
    def __init__(self):
        self.hashes = {}

    def remember(self, path, expected=None):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required evidence file is missing: {path}")
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        if path in self.hashes and self.hashes[path] != actual:
            raise ValueError(f"Evidence changed during reading: {path}")
        self.hashes[path] = actual
        return actual

    def read(self, path):
        self.remember(path)
        return parse_json(Path(path).read_text(encoding="utf-8-sig"))

    def verify(self):
        for path, expected in self.hashes.items():
            if not path.is_file() or sha256(path) != expected:
                raise ValueError(f"An input artifact changed during postprocessing: {path}")


def validate(run_dir):
    """Read only existing evidence. Return no invented or recomputed predictions."""
    run_dir = Path(run_dir).resolve()
    if run_dir.parent.name != "M4" or run_dir.parent.parent.name != "results":
        raise ValueError("--run-dir must identify the official results/M4/<run_id> directory")
    root = run_dir.parents[2]
    evidence = Evidence()
    plan = evidence.read(run_dir / "plan.json")
    selection = evidence.read(run_dir / "selection_complete.json")
    evaluation = evidence.read(run_dir / "evaluation_complete.json")
    provenance = evidence.read(run_dir / "provenance.json")
    policy = evidence.read(run_dir / "main_selection_policy.json")
    primary = evidence.read(run_dir / "primary_model_locked.json")
    started = evidence.read(run_dir / "evaluation_started.json")
    selection_started = evidence.read(run_dir / "selection_started.json")
    if selection.get("status") != "SELECTED_ALL_6" or evaluation.get("status") != "PASS":
        raise ValueError("A successful six-model selection and completed official evaluation are required")
    if (run_dir / "selection_failure.json").exists() or (run_dir / "evaluation_failure.json").exists():
        raise ValueError("The run contains a failure marker; do not summarize it as a completed success")
    payload = {key: value for key, value in plan.items() if key not in ("digest", "json", "cv_estimators")}
    if digest(payload) != plan.get("digest"):
        raise ValueError("The frozen plan digest is invalid")
    names = tuple(item["name"] for item in plan["experiments"])
    if names != NAMES or set(selection.get("experiments", {})) != set(names):
        raise ValueError("The plan and selection must contain all six official experiments")
    if plan.get("seed") != 42 or plan.get("num_folds") != 3 or plan.get("selection_metric") != "f1_fake" or plan.get("smoke") is not False:
        raise ValueError("The plan is not the full official seed42/CV3/F1_fake protocol")
    for document in (selection, evaluation, policy, primary, started, selection_started):
        if document.get("plan_digest") != plan["digest"]:
            raise ValueError("A run marker belongs to a different plan")
    if selection.get("run_id") != run_dir.name:
        raise ValueError("Selection run_id differs from the supplied directory")
    selection_sha = evidence.hashes[(run_dir / "selection_complete.json").resolve()]
    for document in (evaluation, primary, started):
        key = "selection_sha256"
        if document.get(key) != selection_sha:
            raise ValueError("The evaluation/primary decision is not bound to this six-model selection")
    expected_policy = {"status": "FROZEN_BEFORE_FIT", "metric": "cv_f1_fake", "label": 1,
                       "direction": "maximize", "tie_breaker": TIE_BREAKER,
                       "experiment_order": list(names)}
    if any(policy.get(key) != value for key, value in expected_policy.items()):
        raise ValueError("The pre-fit primary-model policy differs from CV maximization and frozen-order ties")
    if primary.get("status") != "LOCKED_BEFORE_TEST" or primary.get("selection_scope") != "TRAIN_CV_ONLY" or primary.get("tie_breaker") != TIE_BREAKER:
        raise ValueError("The primary model was not locked using TRAIN CV before TEST")
    times = [timestamp(policy["frozen_at"]), timestamp(selection_started["started_at"]),
             timestamp(selection["finished_at"]), timestamp(primary["locked_at"]),
             timestamp(started["started_at"]), timestamp(evaluation["finished_at"])]
    if times != sorted(times):
        raise ValueError("Evidence timestamps do not show policy→fit→selection→primary lock→TEST→completion")

    csv_path = run_dir / "results.csv"
    evidence.remember(csv_path, evaluation.get("results_sha256"))
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("results.csv does not have exactly the nine contract columns in order")
        raw_rows = list(reader)
    if len(raw_rows) != 6:
        raise ValueError("Official results.csv must contain exactly six rows")
    rows = {}
    for raw in raw_rows:
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError("results.csv contains an incomplete or overlong row")
        name = f"{raw['model']}_{raw['feature_set']}"
        if name not in names or name in rows:
            raise ValueError("results.csv contains an unexpected or duplicate model/feature pair")
        row = {"feature_set": raw["feature_set"], "model": raw["model"], "params": parse_json(raw["params"])}
        if not isinstance(row["params"], dict):
            raise ValueError("Classifier params must be a JSON object")
        row.update({key: number(raw[key], f"{name}.{key}", key != "train_time_s") for key in COLUMNS[3:]})
        rows[name] = row
    marker_rows = {f"{row['model']}_{row['feature_set']}": row for row in evaluation.get("rows", [])}
    if set(marker_rows) != set(names) or len(evaluation.get("rows", [])) != 6:
        raise ValueError("The completed evaluation marker does not have six unique result rows")

    for item in plan["experiments"]:
        name, model, feature_set = item["name"], item["model"], item["feature_set"]
        record, row = selection["experiments"][name], rows[name]
        if (record.get("name") != name or record.get("model") != model or record.get("feature_set") != feature_set
                or record.get("selection_scope") != "TRAIN_CV_ONLY"):
            raise ValueError(f"{name}: inconsistent selection identity/scope")
        if item["grid"] != record.get("grid") or len(item["grid"]) != {"LR": 3, "DT": 2, "RF": 4}[model]:
            raise ValueError(f"{name}: selected grid differs from the full frozen grid")
        if item["feature_cols"] != record.get("feature_cols") or len(item["feature_cols"]) != (12 if feature_set == "A" else 20):
            raise ValueError(f"{name}: selected feature whitelist differs")
        if {"id", "group", "label", "class_weight", "cv_fold"} & set(item["feature_cols"]):
            raise ValueError(f"{name}: metadata leaked into the feature whitelist")
        scores = [number(score, name + ".cv_score") for score in record["cv_scores"]]
        if len(scores) != len(item["grid"]):
            raise ValueError(f"{name}: missing CV candidate scores")
        index = max(range(len(scores)), key=scores.__getitem__)
        if record.get("best_index") != index or not close(record["cv_f1_fake"], scores[index]):
            raise ValueError(f"{name}: selected candidate is not the first maximum CV F1_fake")
        if any(record["params"].get(key) != value for key, value in item["grid"][index].items()):
            raise ValueError(f"{name}: chosen hyperparameters differ from the selected candidate")
        if row["params"] != record["params"] or not close(row["train_time_s"], record["train_time_s"]):
            raise ValueError(f"{name}: CSV params/training time differ from TRAIN selection")
        marker_row = marker_rows[name]
        if marker_row.get("params") != row["params"] or any(not close(row[key], marker_row[key]) for key in COLUMNS[3:]):
            raise ValueError(f"{name}: CSV values differ from the evaluation completion marker")
        if evidence.read(run_dir / f"selection_{name}.json") != record:
            raise ValueError(f"{name}: individual selection evidence differs")
        detail = evidence.read(run_dir / f"test_{name}.json")
        if detail != evaluation["details"].get(name):
            raise ValueError(f"{name}: stored TEST metrics differ from the completed evaluation")
        metrics = detail["metrics"]
        counts = []
        for key in ("tn", "fp", "fn", "tp", "n_test"):
            value = metrics[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name}: invalid confusion count {key}")
            counts.append(value)
        tn, fp, fn, tp, n_test = counts
        if n_test != 2040 or tn + fp + fn + tp != n_test:
            raise ValueError(f"{name}: confusion counts do not represent the locked 2040-account TEST")
        expected_test_labels = provenance["summary"]["test_labels"]
        if tn + fp != expected_test_labels["0"] or fn + tp != expected_test_labels["1"]:
            raise ValueError(f"{name}: true-label counts differ from the locked split")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        verified = {"accuracy": (tn + tp) / n_test, "precision_fake": precision, "recall_fake": recall,
                    "f1_fake": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
        if any(not close(metrics[key], row[key]) for key in METRICS) or any(not close(verified[key], row[key]) for key in verified):
            raise ValueError(f"{name}: fake-positive metrics do not agree with stored confusion counts/CSV")
        vectors = detail["vectors"]
        if vectors.get("rows") != 2040 or vectors.get("min_size") != len(item["feature_cols"]) or vectors.get("max_size") != len(item["feature_cols"]) or vectors.get("invalid_vectors") != 0:
            raise ValueError(f"{name}: completed evaluation lacks valid finite feature vectors")
        image = run_dir / f"{name}_confusion.png"
        evidence.remember(image)
        with image.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid confusion PNG: {image}")
        model_path = Path(record["model_path"]).resolve()
        if model_path != root / "models" / "M4" / run_dir.name / name or Path(detail["model_path"]).resolve() != model_path:
            raise ValueError(f"{name}: model directory does not belong to this official run")
        persistence = record["persistence"]
        if persistence.get("status") != "PASS" or not persistence.get("files_sha256"):
            raise ValueError(f"{name}: model persistence did not pass")
        actual_files = {p.relative_to(model_path).as_posix() for p in model_path.rglob("*") if p.is_file()}
        if actual_files != set(persistence["files_sha256"]):
            raise ValueError(f"{name}: saved model file inventory differs from selection")
        for relative, checksum in persistence["files_sha256"].items():
            file = (model_path / relative).resolve()
            if not file.is_relative_to(model_path):
                raise ValueError("Unsafe path in a model artifact manifest")
            evidence.remember(file, checksum)
        for key, content in (("parameter_report", "parameters"), ("prediction_report", "predictions")):
            if key in persistence and evidence.read(Path(persistence[key])) != persistence[content]:
                raise ValueError(f"{name}: save/reload diagnostic report differs")

    choice = max(names, key=lambda name: selection["experiments"][name]["cv_f1_fake"])
    chosen = selection["experiments"][choice]
    if (primary.get("name") != choice or primary.get("model") != chosen["model"]
            or primary.get("feature_set") != chosen["feature_set"] or primary.get("params") != chosen["params"]
            or not close(primary.get("cv_f1_fake"), chosen["cv_f1_fake"])):
        raise ValueError("The locked primary model differs from CV-only maximization with frozen-order ties")
    summary = provenance["summary"]
    if summary.get("train") != 8157 or summary.get("test") != 2040 or provenance.get("seed") != 42:
        raise ValueError("Provenance does not certify the locked official split")
    source_hashes = provenance["source_sha256"]
    if digest(source_hashes) != plan.get("input_digest"):
        raise ValueError("Plan input digest differs from frozen provenance")
    for relative, checksum in source_hashes.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unsafe source provenance path")
        evidence.remember(path, checksum)
    manifest_path = root / "data" / "processed" / "split_manifest.json"
    manifest = evidence.read(manifest_path)
    if manifest != provenance["split_manifest"]:
        raise ValueError("The saved split manifest changed after training")
    smoke = provenance.get("smoke", {})
    if smoke.get("status") != "PASS" or smoke.get("persistence", {}).get("status") != "PASS":
        raise ValueError("The pre-official native persistence smoke did not pass")
    smoke_dir = Path(smoke["result_dir"]).resolve()
    if not smoke_dir.is_relative_to(root / "results" / "smoke_M4"):
        raise ValueError("The fresh smoke evidence is outside this repository")
    if evidence.read(smoke_dir / "smoke_summary.json") != smoke:
        raise ValueError("Fresh smoke summary differs from the frozen run provenance")
    for name, key in (("accounts_final.csv", "accounts_sha256"), ("train_ids.csv", "train_sha256"), ("test_ids.csv", "test_sha256")):
        path = root / "data" / ("M4" if name == "accounts_final.csv" else "processed") / name
        evidence.remember(path, manifest[key])
    for relative in ("notebooks/04_cross_validation.ipynb", "scripts/run_official_m4.py", "scripts/summarize_official_m4.py"):
        if (root / relative).is_file():
            evidence.remember(root / relative)
    evidence.verify()
    return {"run_dir": run_dir, "root": root, "plan": plan, "selection": selection, "evaluation": evaluation,
            "provenance": provenance, "primary": primary, "policy": policy, "choice": choice,
            "rows": rows, "evidence": evidence}


def plot_bars(state, output, mode):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    if mode == "test":
        figure = Figure(figsize=(15, 8), tight_layout=True)
        axes = [figure.add_subplot(2, 3, index + 1) for index in range(5)]
        fields = list(METRICS)
        figure.suptitle("M4 heldout TEST — diagnostics after the primary model was locked", fontsize=13)
    else:
        figure = Figure(figsize=(8, 5), tight_layout=True)
        axes, fields = [figure.add_subplot(111)], ["cv_f1_fake" if mode == "cv" else "train_time_s"]
    FigureCanvasAgg(figure)
    labels = {"accuracy": "Accuracy", "precision_fake": "Precision fake (1)", "recall_fake": "Recall fake (1)",
              "f1_fake": "F1 fake (1)", "auc": "ROC AUC", "cv_f1_fake": "TRAIN 3-fold CV F1 fake (1)",
              "train_time_s": "TRAIN CV + best refit (seconds)"}
    for axis, field in zip(axes, fields):
        for feature_set, offset, color in (("A", -0.19, "#2878B5"), ("B", 0.19, "#E89032")):
            values = [state["selection"]["experiments"][f"{model}_{feature_set}"][field]
                      if field == "cv_f1_fake" else state["rows"][f"{model}_{feature_set}"][field]
                      for model in ("LR", "DT", "RF")]
            bars = axis.bar([index + offset for index in range(3)], values, width=.36,
                            color=color, label=f"{feature_set} ({12 if feature_set == 'A' else 20} features)")
            for model, bar, value in zip(("LR", "DT", "RF"), bars, values):
                text = f"{value:.1f}" if field == "train_time_s" else f"{value:.4f}"
                if mode == "cv" and f"{model}_{feature_set}" == state["choice"]:
                    text += " *"
                axis.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                              xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        axis.set(xticks=[0, 1, 2], xticklabels=["LR", "DT", "RF"], ylabel=labels[field], title=labels[field])
        if field != "train_time_s":
            axis.set_ylim(0, 1.08)
        else:
            axis.set_ylim(bottom=0)
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=.2)
    buffer = BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=170)
        new_bytes(output, buffer.getvalue())
    finally:
        figure.clear()
        buffer.close()


def link(path, output_dir):
    return Path(os.path.relpath(Path(path), output_dir)).as_posix()


def render_report(state, output_dir, selected):
    run, root = state["run_dir"], state["root"]
    selection, provenance, summary = state["selection"], state["provenance"], state["provenance"]["summary"]
    choice = state["choice"]
    def local(path, text=None):
        return f"[{text or Path(path).name}]({link(path, output_dir)})"
    lines = ["# Báo cáo M4 chính thức và bàn giao M5 — TV2", "",
             f"Run: `{run.name}`. Báo cáo được tạo từ artifact có sẵn; không fit, không predict hay đánh giá TEST lại.", "",
             f"**Mô hình chính: {choice}**, đã khóa trước TEST bằng CV F1_fake={selected['cv_f1_fake']:.6f}. "
             "Tie-break: thứ tự sáu thí nghiệm trong kế hoạch đóng băng. Không chọn lại mô hình theo TEST.", "",
             f"Bằng chứng: {local(run / 'primary_model_locked.json')}, {local(run / 'main_selection_policy.json')}, "
             f"{local(run / 'selection_complete.json')} và {local(run / 'evaluation_complete.json')}.", "",
             "## 1. Dữ liệu, môi trường và quy trình", "",
             f"- Runtime: `{provenance['runtime']}`.",
             f"- Repository: `{provenance['git']['origin']}`; branch `{provenance['git']['branch']}`; commit `{provenance['git']['commit']}`.",
             "- M4: 10.197 tài khoản, 1.083 thật (0), 9.114 giả (1); cùng ID/label/group giữa CSV, A và B.",
             f"- Split đã lưu: TRAIN={summary['train']}, TEST={summary['test']}; seed=42; không tạo lại split.",
             f"- Nhãn TRAIN: `{summary['train_labels']}`; nhãn TEST: `{summary['test_labels']}`.",
             f"- Class weights cố định từ outer TRAIN: `{state['plan']['class_weights']}`; không lấy TEST để tính trọng số.",
             "- A có 12 feature profile; B có 20 feature (12 profile + 8 hành vi). id/group/label/weight/cv_fold không vào vector.",
             "- Median Imputer nằm trong Pipeline và học riêng từng CV train fold. StandardScaler chỉ dùng với LR. "
             "B giữ std_tweet_len_missing; null std_tweet_len được xử lý từ TRAIN.",
             "- CV 3-fold chọn F1 của lớp giả=1, không phải weighted F1. Cả sáu lựa chọn và save/reload hoàn tất trước khi đánh giá cùng TEST.",
             "- train_time_s bao gồm CV và refit mô hình tốt nhất trên toàn TRAIN; không gồm dự đoán TEST, vẽ hình và hậu xử lý.", "",
             f"Fresh smoke trước huấn luyện chính thức: **{provenance['smoke']['status']}**, "
             f"{provenance['smoke']['rows']} hàng TRAIN thật, B/DT CV3 một ứng viên, "
             f"{provenance['smoke']['std_tweet_len_null']} hàng có std null được giữ nguyên cờ thiếu. "
             "Smoke này khác với reference serialization của từng mô hình chính thức (10 hàng/group, thường 60 hàng TRAIN); "
             "sáu mô hình chính thức vẫn fit CV và refit trên outer TRAIN 8.157 hàng.", "",
             f"Bằng chứng smoke: {local(Path(provenance['smoke']['result_dir']) / 'smoke_summary.json')}.", "",
             f"Nguồn: {local(root / 'data/M4/accounts_final.csv')}, {local(root / 'data/M4/features_A_final.parquet')}, "
             f"{local(root / 'data/M4/features_B_final.parquet')}.", "",
             f"Khóa split: {local(root / 'data/processed/train_ids.csv')}, {local(root / 'data/processed/test_ids.csv')}, "
             f"{local(root / 'data/processed/split_manifest.json')}.", "",
             "| Group | Tổng | TRAIN | TEST |", "|---|---:|---:|---:|"]
    for row in summary["split"]["groups"]:
        lines.append(f"| {row['group']} | {row['total']} | {row['train']} | {row['test']} |")
    lines += ["", f"Fold counts trên TRAIN: `{summary['folds']}`.", "", "## 2. Kết quả sáu thí nghiệm", "",
              "| Thí nghiệm | CV F1_fake | Accuracy | Precision_fake | Recall_fake | F1_fake | AUC | CV+refit (s) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        row, record = state["rows"][name], selection["experiments"][name]
        values = " | ".join(f"{row[key]:.6f}" for key in METRICS)
        lines.append(f"| {name}{' **(mô hình chính)**' if name == choice else ''} | {record['cv_f1_fake']:.6f} | {values} | {row['train_time_s']:.2f} |")
    lines += ["", f"CSV gốc theo hợp đồng (giữ nguyên 9 cột): {local(run / 'results.csv')}.", "",
              "![CV A/B](cv_f1_A_vs_B.png)", "", "![TEST A/B](test_metrics_A_vs_B.png)", "",
              "![Thời gian A/B](train_time_A_vs_B.png)", "", "TEST được dùng để báo cáo và chẩn đoán sau khi khóa mô hình; các biểu đồ không thay đổi lựa chọn chính.", "",
              "| Model | ΔCV F1 (B−A) | ΔTEST F1 (B−A) | ΔAUC (B−A) | Δthời gian (s) |", "|---|---:|---:|---:|---:|"]
    for model in ("LR", "DT", "RF"):
        a, b = state["rows"][model + "_A"], state["rows"][model + "_B"]
        delta_cv = selection["experiments"][model + "_B"]["cv_f1_fake"] - selection["experiments"][model + "_A"]["cv_f1_fake"]
        lines.append(f"| {model} | {delta_cv:+.6f} | {b['f1_fake']-a['f1_fake']:+.6f} | {b['auc']-a['auc']:+.6f} | {b['train_time_s']-a['train_time_s']:+.2f} |")
    lines += ["", "## 3. Grid, tham số và mô hình đã lưu", ""]
    for name in NAMES:
        record = selection["experiments"][name]
        lines += [f"### {name}", "", f"Model: {local(Path(record['model_path']), name)}. "
                  f"Save/reload: **{record['persistence']['status']}**, đối chiếu {record['persistence']['rows']} hàng TRAIN thật. "
                  "Đây là kiểm tra serialization trên reference TRAIN, không phải kiểm tra toàn bộ TEST.", "",
                  f"Grid đã khóa: `{canonical(record['grid'])}`.", "",
                  f"CV scores theo thứ tự grid: `{record['cv_scores']}`. Chọn index `{record['best_index']}` (0-based), "
                  f"grid tốt nhất `{canonical(record['grid'][record['best_index']])}`.", "", "Tham số classifier đầy đủ:", "", "```json",
                  json.dumps(record["params"], ensure_ascii=False, sort_keys=True, indent=2), "```", "",
                  f"Chi tiết preprocessing/params/persistence: {local(run / ('selection_' + name + '.json'))}.", ""]
    lines += ["## 4. Confusion matrix trên cùng TEST", "",
              "Hàng là nhãn thật, cột là dự đoán; thứ tự genuine=0, fake=1. Precision/Recall/F1 lấy fake=1 làm lớp dương.", "",
              "| Thí nghiệm | TN | FP | FN | TP | TEST | Hình |", "|---|---:|---:|---:|---:|---:|---|"]
    for name in NAMES:
        metrics = state["evaluation"]["details"][name]["metrics"]
        lines.append(f"| {name} | {metrics['tn']} | {metrics['fp']} | {metrics['fn']} | {metrics['tp']} | {metrics['n_test']} | "
                     f"{local(run / (name + '_confusion.png'))} |")
    lines += ["", f"![Confusion của mô hình chính]({link(run / (choice + '_confusion.png'), output_dir)})", "",
              "## 5. Bàn giao M5 và toàn vẹn", "",
              "| Artifact | Vị trí |", "|---|---|",
              f"| Kết quả chính thức 6 dòng/9 cột | {local(run / 'results.csv')} |",
              f"| Mô hình chính đã khóa trước TEST | {local(run / 'primary_model_locked.json')} |",
              "| Tóm tắt lựa chọn chính | [selected_main_model.json](selected_main_model.json) |",
              "| Báo cáo M4/M5 | [bao_cao_M4_M5.md](bao_cao_M4_M5.md) |",
              "| So sánh CV A/B | [cv_f1_A_vs_B.png](cv_f1_A_vs_B.png) |",
              "| So sánh TEST A/B | [test_metrics_A_vs_B.png](test_metrics_A_vs_B.png) |",
              "| So sánh thời gian | [train_time_A_vs_B.png](train_time_A_vs_B.png) |",
              "| Danh mục đầy đủ và SHA-256 | [m5_artifact_inventory.json](m5_artifact_inventory.json) |",
              "| Kết quả kiểm chứng artifact | [validation_summary.json](validation_summary.json) |"]
    for name in NAMES:
        lines.append(f"| PipelineModel {name} | {local(Path(selection['experiments'][name]['model_path']))} |")
    for filename in ("plan.json", "provenance.json", "selection_complete.json", "evaluation_complete.json", "training.log"):
        if (run / filename).is_file():
            lines.append(f"| {filename} | {local(run / filename)} |")
    for relative in ("notebooks/04_cross_validation.ipynb", "src/models.py", "src/evaluate.py", "src/splits.py", "src/official_training.py", "scripts/run_official_m4.py", "scripts/summarize_official_m4.py"):
        if (root / relative).is_file():
            lines.append(f"| Code {relative} | {local(root / relative)} |")
    lines += ["", f"Đã kiểm tra SHA-256 nguồn/split/code đã khóa, CSV, marker và file của sáu mô hình; "
              "không chỉnh results.csv, dữ liệu, mô hình hay các artifact huấn luyện. Danh mục JSON chứa checksum cụ thể.", "",
              "## 6. Lỗi và chẩn đoán serialization", "",
              "Không có marker `selection_failure.json` hoặc `evaluation_failure.json` trong run. "
              "Cả sáu mô hình đều có persistence **PASS**, marker selection **SELECTED_ALL_6** và evaluation **PASS**. "
              "Hậu xử lý xác minh artifact; không tự phân loại các cảnh báo trong log Terminal thành lỗi thực thi.", "",
              "Khác biệt default outputCol mang UID của Imputer được liệt kê bên dưới khi có. "
              "Đây là default đơn cột không hoạt động khi inputCols/outputCols đa cột đã được đặt và giữ nguyên; "
              "không bỏ qua khác biệt tham số hoạt động. Bằng chứng trước/sau và điều kiện kiểm tra nằm trong parameter report gốc.", ""]
    inactive_found = False
    for name in NAMES:
        persistence = selection["experiments"][name]["persistence"]
        inactive = persistence.get("parameters", {}).get("inactive_defaults", [])
        if inactive:
            inactive_found = True
            lines += [f"### {name}: default không hoạt động", "",
                      f"Báo cáo đầy đủ: {local(Path(persistence['parameter_report']))}.", "", "```json",
                      json.dumps(inactive, ensure_ascii=False, sort_keys=True, indent=2), "```", ""]
    if not inactive_found:
        lines += ["Không ghi nhận khác biệt default Imputer không hoạt động trong các artifact của run này.", ""]
    lines += [
              "M2/M3 không được đưa vào bảng này. Kết quả phản ánh M4 và split seed42 đã khóa; chưa chứng minh khả năng tổng quát trên mạng xã hội/dataset khác. "
              "Việc chọn mô hình giữ nguyên quyết định CV trước TEST.", ""]
    return "\n".join(lines)


def summarize(run_dir, output_dir=None):
    state = validate(run_dir)
    run = state["run_dir"]
    output = (Path(output_dir) if output_dir is not None else run / "M5_summary").resolve()
    if not output.is_relative_to(run) or output == run:
        raise ValueError("New report output must be a new child directory of the official run")
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a fresh --output-dir: {output}")
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(state["root"] / "spark_tmp" / "matplotlib"))
    chosen = state["selection"]["experiments"][state["choice"]]
    selected = {"status": "SELECTED_BY_TRAIN_CV_BEFORE_TEST", "name": state["choice"],
                "feature_set": chosen["feature_set"], "model": chosen["model"], "cv_f1_fake": chosen["cv_f1_fake"],
                "params": chosen["params"], "model_path": chosen["model_path"],
                "selection_scope": "TRAIN_CV_ONLY", "tie_breaker": TIE_BREAKER,
                "plan_digest": state["plan"]["digest"], "selection_sha256": sha256(run / "selection_complete.json"),
                "primary_lock_sha256": sha256(run / "primary_model_locked.json"),
                "locked_at": state["primary"]["locked_at"], "test_metrics_used_for_selection": False}
    new_json(output / "selected_main_model.json", selected)
    plot_bars(state, output / "cv_f1_A_vs_B.png", "cv")
    plot_bars(state, output / "test_metrics_A_vs_B.png", "test")
    plot_bars(state, output / "train_time_A_vs_B.png", "time")
    new_bytes(output / "bao_cao_M4_M5.md", render_report(state, output, selected).encode("utf-8"))
    state["evidence"].verify()
    checks = {"status": "PASS", "created_at": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
              "run_id": run.name, "input_files_verified": len(state["evidence"].hashes), "models": list(NAMES),
              "results_csv_columns": list(COLUMNS), "n_result_rows": 6, "n_test_each": 2040,
              "primary_model": state["choice"], "selection_used_test": False,
              "spark_used": False, "model_fit_or_transform_used": False, "original_artifacts_changed": False}
    new_json(output / "validation_summary.json", checks)
    inventory = {"run_dir": str(run), "output_dir": str(output), "main_model": state["choice"],
                 "verified_input_files": {str(path): checksum for path, checksum in sorted(state["evidence"].hashes.items())},
                 "created_files": {path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
                 "inventory_self_hash": "not included to avoid self-reference"}
    new_json(output / "m5_artifact_inventory.json", inventory)
    return {"status": "PASS", "output_dir": str(output), "selected_main_model": state["choice"],
            "report": str(output / "bao_cao_M4_M5.md"), "source_csv_sha256": sha256(run / "results.csv")}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="A fresh child directory; default: RUN_DIR/M5_summary")
    args = parser.parse_args()
    result = summarize(args.run_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
