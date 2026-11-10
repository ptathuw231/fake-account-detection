"""Create and verify a local, portable M5 Drive handover ZIP.

This script does not upload, send, fit, predict, modify existing files, or use
Spark. Run it after the real M5 tests have produced a PASS summary and report.
Every output is created in a fresh results/M5_handover/<run-id> directory.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys
from uuid import uuid4
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.handover_integrity import HISTORICAL_NOTEBOOK, resolve_historical_source


OFFICIAL_RUN = "20261109_111834_1dc92972"
MODEL_NAMES = {"LR_A", "DT_A", "RF_A", "LR_B", "DT_B", "RF_B"}
RESULT_COLUMNS = [
    "feature_set", "model", "params", "accuracy", "precision_fake",
    "recall_fake", "f1_fake", "auc", "train_time_s",
]
ARCHIVE_ROOT = "fake-account-detection"
MANIFEST_NAME = "HANDOVER_M5_MANIFEST.json"
VIETNAM_TIME = timezone(timedelta(hours=7))
CHUNK_SIZE = 1024 * 1024
FORBIDDEN_COMPONENTS = {
    ".git", ".venv", "__pycache__", ".ipynb_checkpoints", "spark_tmp", "downloads",
}


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _fingerprint(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def _relative_name(name: str) -> str:
    """Reject absolute paths and traversal before considering any source file."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Expected a nonempty project-relative POSIX path: {name!r}")
    path = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if path.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError(f"An absolute source path is not permitted: {name}")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Unsafe source/archive path: {name}")
    if any(part.lower() in FORBIDDEN_COMPONENTS for part in path.parts):
        raise ValueError(f"Excluded directory in handover source: {name}")
    return path.as_posix()


def _source(root: Path, relative: str) -> Path:
    relative = _relative_name(relative)
    path = root / relative
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or resolved != path.absolute() or not resolved.is_file():
        raise ValueError(f"Source must be an ordinary file inside the project, without links: {relative}")
    return resolved


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        rows = list(reader)
    if header is None or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV: {path}")
    return header, rows


def audit_official_run(project_root: Path) -> dict:
    """Read-only verification of the original 235-file M4 handover and models."""
    root = Path(project_root).resolve(strict=True)
    run = root / "results" / "M4" / OFFICIAL_RUN
    handover = _load_json(_source(root, f"results/M4/{OFFICIAL_RUN}/handover_manifest.json"))
    if (handover.get("status") != "PASS" or handover.get("run_id") != OFFICIAL_RUN
            or set(handover.get("models", [])) != MODEL_NAMES
            or handover.get("primary_model") != "RF_B"
            or handover.get("test_evaluations_each") != 1):
        raise ValueError("The original M4 handover is not the certified six-model run")
    hashes = handover.get("files_sha256")
    if not isinstance(hashes, dict) or len(hashes) != 235:
        raise ValueError("The original handover must contain exactly 235 protected SHA-256 entries")
    archived_sources = {}
    for name, expected in hashes.items():
        proof = resolve_historical_source(root, name, expected)
        if proof != _source(root, name):
            archived_sources[name] = proof.relative_to(root).as_posix()
        if _fingerprint(proof)["sha256"] != expected:
            raise ValueError(f"Original M4 handover checksum changed: {name}")

    selection_path = _source(root, f"results/M4/{OFFICIAL_RUN}/selection_complete.json")
    selection = _load_json(selection_path)
    experiments = selection.get("experiments", {})
    if selection.get("status") != "SELECTED_ALL_6" or set(experiments) != MODEL_NAMES:
        raise ValueError("The original selection marker does not certify all six models")
    model_root = root / "models" / "M4" / OFFICIAL_RUN
    if {path.name for path in model_root.iterdir() if path.is_dir()} != MODEL_NAMES:
        raise ValueError("The model directory must contain exactly the six official model directories")
    model_hashes = 0
    for name, record in experiments.items():
        protected = record.get("persistence", {}).get("files_sha256", {})
        if record.get("persistence", {}).get("status") != "PASS" or not protected:
            raise ValueError(f"Model persistence was not certified: {name}")
        directory = model_root / name
        observed = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if observed != set(protected):
            raise ValueError(f"Saved model file inventory changed: {name}")
        for relative, expected in protected.items():
            source = _source(root, f"models/M4/{OFFICIAL_RUN}/{name}/{_relative_name(relative)}")
            if _fingerprint(source)["sha256"] != expected:
                raise ValueError(f"Saved model checksum changed: {name}/{relative}")
        model_hashes += len(protected)
    if model_hashes != 168:
        raise ValueError(f"Expected 168 certified model artifact hashes; found {model_hashes}")

    result_path = _source(root, f"results/M4/{OFFICIAL_RUN}/results.csv")
    header, rows = _read_csv(result_path)
    pairs = {(row.get("model"), row.get("feature_set")) for row in rows}
    if header != RESULT_COLUMNS or len(rows) != 6 or pairs != {
        (model, feature_set) for model in ("LR", "DT", "RF") for feature_set in ("A", "B")
    }:
        raise ValueError("Official results.csv must contain the nine contract columns and six unique rows")
    for row in rows:
        if not isinstance(json.loads(row["params"]), dict):
            raise ValueError("Official model parameters must be JSON objects")
        for name in RESULT_COLUMNS[3:]:
            value = float(row[name])
            if not math.isfinite(value) or (value < 0 if name == "train_time_s" else not 0 <= value <= 1):
                raise ValueError(f"Invalid existing official result: {name}={value}")
    evaluation = _load_json(_source(root, f"results/M4/{OFFICIAL_RUN}/evaluation_complete.json"))
    if (evaluation.get("status") != "PASS"
            or evaluation.get("results_sha256") != _fingerprint(result_path)["sha256"]
            or evaluation.get("selection_sha256") != _fingerprint(selection_path)["sha256"]
            or evaluation.get("plan_digest") != selection.get("plan_digest")
            or len(evaluation.get("rows", [])) != 6
            or set(evaluation.get("details", {})) != MODEL_NAMES
            or any(item.get("metrics", {}).get("n_test") != 2040
                   for item in evaluation.get("details", {}).values())):
        raise ValueError("The certified evaluation marker no longer matches the saved results/selection")

    main = _load_json(_source(root, f"results/M4/{OFFICIAL_RUN}/M5_summary/selected_main_model.json"))
    if (main.get("name") != "RF_B" or main.get("status") != "SELECTED_BY_TRAIN_CV_BEFORE_TEST"
            or main.get("selection_scope") != "TRAIN_CV_ONLY"
            or main.get("test_metrics_used_for_selection") is not False):
        raise ValueError("The primary model must remain RF_B selected from TRAIN CV before TEST")
    validation = _load_json(_source(root, f"results/M4/{OFFICIAL_RUN}/M5_summary/validation_summary.json"))
    if validation.get("status") != "PASS" or validation.get("selection_used_test") is not False:
        raise ValueError("The existing M5 result-summary validation is not PASS")
    split = _load_json(_source(root, "data/processed/split_manifest.json"))
    for key, relative in (
        ("accounts_sha256", "data/M4/accounts_final.csv"),
        ("train_sha256", "data/processed/train_ids.csv"),
        ("test_sha256", "data/processed/test_ids.csv"),
    ):
        if split.get(key) != _fingerprint(_source(root, relative))["sha256"]:
            raise ValueError(f"Locked account split checksum differs: {relative}")
    if split.get("seed") != 42:
        raise ValueError("The certified account split must retain seed 42")
    return {
        "status": "PASS", "run_id": OFFICIAL_RUN, "protected_m4_files": 235,
        "model_artifact_hashes": model_hashes, "models": sorted(MODEL_NAMES),
        "archived_source_paths": archived_sources,
        "result_rows": len(rows), "result_columns": header, "primary_model": "RF_B",
        "test_predictions_or_evaluations_performed_by_packager": 0,
    }


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *arguments],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _check_git_safeguards(root: Path) -> dict:
    if not (root / ".git").exists():
        raise ValueError("Package from the official cloned project, not the old ZIP workspace")
    if _git(root, "ls-files", "data", "models", "results"):
        raise ValueError("Data, models or results are already tracked by Git; review before packaging")
    paths = [
        "data/M4/accounts_final.csv", "data/processed/train_ids.csv", "data/processed/test_ids.csv",
        "data/M4/features_A_final.parquet/_SUCCESS",
        f"results/M4/{OFFICIAL_RUN}/results.csv", f"results/M4/{OFFICIAL_RUN}/evaluation_complete.json",
        "results/M5_handover/check.zip",
        *[f"models/M4/{OFFICIAL_RUN}/{name}/metadata/part-00000" for name in sorted(MODEL_NAMES)],
    ]
    for relative in paths:
        if not _git(root, "check-ignore", "--", relative):
            raise ValueError(f"Protected data/model/result path is not ignored by Git: {relative}")
    return {"status": "PASS", "origin": _git(root, "remote", "get-url", "origin"),
            "branch": _git(root, "branch", "--show-current"), "commit": _git(root, "rev-parse", "HEAD"),
            "checked_ignored_paths": paths, "tracked_data_models_results": []}


def _test_evidence(root: Path, path: Path) -> tuple[Path, dict]:
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve(strict=True)
    base = root / "results" / "M5_demo"
    if not path.is_relative_to(base) or len(path.relative_to(base).parts) != 2 or path.name != "summary.json":
        raise ValueError("--test-evidence must be results/M5_demo/<run-id>/summary.json inside this project")
    path = _source(root, path.relative_to(root).as_posix())
    summary = _load_json(path)
    if (summary.get("status") != "PASS" or summary.get("errors") not in (None, [])
            or summary.get("failure") is not None or summary.get("cleanup_errors") not in (None, [])):
        raise ValueError("Real M5 test evidence must be PASS without errors before packaging")
    report = f"reports/kiem_thu_M5_{path.parent.name}.md"
    _source(root, report)
    return path, summary


def _collect_sources(root: Path, evidence: Path) -> dict[str, Path]:
    selected: dict[str, Path] = {}

    def add(relative: str) -> None:
        selected[relative] = _source(root, relative)

    def tree(relative: str) -> None:
        directory = root / relative
        if not directory.is_dir() or directory.resolve() != directory.absolute():
            raise ValueError(f"A required ordinary source directory is missing: {relative}")
        files = [path for path in directory.rglob("*") if path.is_file()]
        if not files:
            raise ValueError(f"A required source directory is empty: {relative}")
        for path in files:
            add(path.relative_to(root).as_posix())

    for relative in (
        ".gitignore", ".gitattributes", "README.md", "README_M5.md", "hop_dong_du_lieu.txt", "config.py", "requirements.txt",
        "requirements_m5_snapshot.txt",
        "predict_test.py", "app/app.py", "app/__init__.py", "app/official_results.py", "app/dashboard.css",
        ".streamlit/config.toml", "src/inference.py", "src/models.py", "src/evaluate.py",
        "src/splits.py", "src/official_training.py", "src/spark_session.py", "src/__init__.py",
        "notebooks/03_train_models.ipynb", "notebooks/04_cross_validation.ipynb",
        "scripts/test_m5_demo.py", "scripts/package_m5_handover.py",
        "reports/danh_sach_commit_M5.md", f"reports/kiem_thu_M5_{evidence.parent.name}.md",
        "data/processed/train_ids.csv", "data/processed/test_ids.csv", "data/processed/split_manifest.json",
        "data/M4/accounts_final.csv",
    ):
        add(relative)
    # Code and reports only: raw datasets, other runs and virtual environments
    # cannot enter through these directory scans.
    for directory, pattern in (("src", "*.py"), ("scripts", "*.py"), ("reports", "*.md")):
        for path in (root / directory).glob(pattern):
            if path.is_file():
                add(path.relative_to(root).as_posix())
    for optional in ("requirements_M5.txt", "requirements-m5.txt"):
        if (root / optional).is_file():
            add(optional)
    # Include the unchanged historical notebook whenever present. Updated
    # working notebooks and their real outputs retain their normal paths.
    if (root / HISTORICAL_NOTEBOOK).is_file():
        add(HISTORICAL_NOTEBOOK)
    tree("data/M4/features_A_final.parquet")
    tree("data/M4/features_B_final.parquet")
    tree(f"models/M4/{OFFICIAL_RUN}")
    tree(f"results/M4/{OFFICIAL_RUN}")
    tree("results/M4_preflight/20261109_111716_d8e3a925")
    tree(evidence.parent.relative_to(root).as_posix())
    old = _load_json(root / "results" / "M4" / OFFICIAL_RUN / "handover_manifest.json")
    missing = set(old["files_sha256"]) - set(selected)
    if missing:
        raise ValueError(f"The explicit portable bundle is missing old protected handover files: {sorted(missing)}")
    names = sorted(selected)
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Case-colliding paths would not be portable on Windows")
    return {name: selected[name] for name in names}


def _drive_readme() -> bytes:
    return f"""# M5 — bàn giao qua Drive

Đây là bản sao bàn giao cục bộ. Script không tải lên Drive, gửi file, huấn luyện
lại hoặc dự đoán/đánh giá lại Test. Run chính thức: {OFFICIAL_RUN}; mô hình chính
RF_B đã được khóa bằng TRAIN CV trước TEST. Giữ toàn bộ 6 PipelineModel để đối chiếu.

1. Đối chiếu SHA-256 của file ZIP với file .sha256.txt cạnh ZIP. Manifest JSON và
   checksums.csv ngoài ZIP liệt kê checksum và số byte của mọi file nội dung.
2. Giải nén vào thư mục riêng. Thư mục gốc bên trong là `{ARCHIVE_ROOT}/`.
   Không giải nén đè dự án đang có. Giữ các file Parquet, _SUCCESS và .crc.
3. Đọc README_M5.md và reports/danh_sach_commit_M5.md. Tạo .venv mới bằng Python
   3.11, cài dependencies theo README; dùng Java 17 và PySpark 3.5.3. Virtualenv,
   Java, Hadoop native binaries, .git, raw data và Downloads không nằm trong ZIP.
4. Chạy CLI/app theo README_M5.md. Không chia lại train_ids/test_ids, không chỉnh
   checksum/manifest, không dùng dữ liệu M2/M3 cho kết quả chính thức.
5. Các đường dẫn tuyệt đối trong log/metadata lịch sử là nguồn gốc của run cũ;
   code M5 định vị artifacts theo thư mục dự án mới. Không chỉnh file mô hình.
6. Bộ ZIP chứa dữ liệu, mô hình và kết quả phục vụ Drive; không commit bundle
   này lên GitHub. Giữ các quy tắc ignore trong .gitignore.

HANDOVER_M5_MANIFEST.json có bản sao giống byte ở ngoài ZIP. Manifest tự loại
checksum của chính nó để tránh tham chiếu vòng; mọi member còn lại đều có
SHA-256 và size trong trường files. Script mở lại ZIP, đọc toàn bộ member,
xác minh bytes/checksum và kiểm tra không có member thừa trước khi báo PASS.
""".encode("utf-8")


def _write_exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def _zip_info(name: str, moment: datetime) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=moment.timetuple()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def package_handover(project_root: Path, test_evidence: Path) -> dict:
    """Create a complete local ZIP and return verified artifact paths/counts."""
    root = Path(project_root).resolve(strict=True)
    # All prerequisites are read and validated before creating an output folder.
    official = audit_official_run(root)
    safeguards = _check_git_safeguards(root)
    evidence_path, evidence = _test_evidence(root, test_evidence)
    sources = _collect_sources(root, evidence_path)
    initial = {name: _fingerprint(path) for name, path in sources.items()}
    moment = datetime.now(VIETNAM_TIME)
    run_id = moment.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    parent = root / "results" / "M5_handover"
    parent.mkdir(parents=True, exist_ok=True)
    if parent.resolve() != parent.absolute():
        raise ValueError("The handover output directory must not be a link or junction")
    output = parent / run_id
    output.mkdir(exist_ok=False)

    generated_readme = _drive_readme()
    contents = {name: {**value, "kind": "source"} for name, value in initial.items()}
    contents["DRIVE_README.md"] = {
        "sha256": hashlib.sha256(generated_readme).hexdigest(),
        "size": len(generated_readme), "kind": "generated_instructions",
    }
    manifest = {
        "format_version": 1, "status": "SOURCE_SNAPSHOT_VERIFIED", "created_at": moment.isoformat(),
        "official_run": OFFICIAL_RUN, "primary_model": "RF_B", "archive_root": ARCHIVE_ROOT + "/",
        "source_file_count": len(sources), "content_file_count": len(contents),
        "source_total_bytes": sum(int(value["size"]) for value in initial.values()),
        "official_audit": official, "git_safeguards": safeguards,
        "test_evidence": evidence_path.relative_to(root).as_posix(), "test_evidence_status": evidence["status"],
        "files": contents,
        "manifest_self_hash": "Excluded: this exact manifest is the sole member not listed in files, to avoid circular hashing.",
        "zip_checksum": "Recorded in the external M5_handover.zip.sha256.txt after full ZIP verification.",
        "upload_performed": False,
    }
    manifest_bytes = _json_bytes(manifest)
    manifest_path = output / MANIFEST_NAME
    _write_exclusive(manifest_path, manifest_bytes)
    archive_path = output / "M5_handover.zip"
    archive_manifest_name = f"{ARCHIVE_ROOT}/{MANIFEST_NAME}"
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for relative, source in sources.items():
            digest = hashlib.sha256()
            size = 0
            name = f"{ARCHIVE_ROOT}/{relative}"
            with source.open("rb") as reader, archive.open(_zip_info(name, moment), "w", force_zip64=True) as member:
                for chunk in iter(lambda: reader.read(CHUNK_SIZE), b""):
                    member.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if {"sha256": digest.hexdigest(), "size": size} != initial[relative]:
                raise ValueError(f"A source changed while it was streamed into the ZIP: {relative}")
        archive.writestr(_zip_info(f"{ARCHIVE_ROOT}/DRIVE_README.md", moment), generated_readme)
        archive.writestr(_zip_info(archive_manifest_name, moment), manifest_bytes)

    expected_names = {f"{ARCHIVE_ROOT}/{name}" for name in contents} | {archive_manifest_name}
    with zipfile.ZipFile(archive_path, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != expected_names:
            raise ValueError("ZIP inventory has duplicate, missing or extra members")
        if archive.read(archive_manifest_name) != manifest_bytes:
            raise ValueError("The internal manifest differs from the external manifest")
        for relative, expected in contents.items():
            digest = hashlib.sha256()
            size = 0
            with archive.open(f"{ARCHIVE_ROOT}/{relative}", "r") as reader:
                for chunk in iter(lambda: reader.read(CHUNK_SIZE), b""):
                    size += len(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected["sha256"] or size != expected["size"]:
                raise ValueError(f"Reopened ZIP member checksum/size differs: {relative}")
    # Recheck all source bytes and inventories after streaming/reopening the ZIP.
    final_sources = _collect_sources(root, evidence_path)
    if set(final_sources) != set(sources):
        raise ValueError("Source inventory changed while packaging")
    changed = [name for name, source in sources.items() if _fingerprint(source) != initial[name]]
    if changed:
        raise ValueError(f"Source content changed while packaging: {changed}")
    audit_official_run(root)

    checksum_buffer = io.StringIO(newline="")
    writer = csv.writer(checksum_buffer, lineterminator="\n")
    writer.writerow(["archive_member", "sha256", "size_bytes", "kind"])
    for relative, record in sorted(contents.items()):
        writer.writerow([f"{ARCHIVE_ROOT}/{relative}", record["sha256"], record["size"], record["kind"]])
    checksum_path = output / "checksums.csv"
    _write_exclusive(checksum_path, checksum_buffer.getvalue().encode("utf-8"))
    checksum_buffer.close()
    archive_record = _fingerprint(archive_path)
    archive_checksum_path = output / "M5_handover.zip.sha256.txt"
    _write_exclusive(archive_checksum_path, f"{archive_record['sha256']}  {archive_path.name}\n".encode("ascii"))
    result = {
        "status": "PASS", "output_dir": str(output), "zip_path": str(archive_path),
        "manifest_path": str(manifest_path), "checksums_csv": str(checksum_path),
        "zip_sha256_path": str(archive_checksum_path), "zip_sha256": archive_record["sha256"],
        "zip_size_bytes": archive_record["size"], "source_files": len(sources),
        "content_files": len(contents), "zip_members": len(expected_names),
        "official_run": OFFICIAL_RUN, "models": sorted(MODEL_NAMES),
        "old_protected_m4_hashes_verified": official["protected_m4_files"],
        "model_artifact_hashes_verified": official["model_artifact_hashes"],
        "all_source_hashes_unchanged": True, "zip_reopened_all_member_bytes_verified": True,
        "test_evidence": str(evidence_path), "test_evidence_status": "PASS",
        "upload_performed": False, "fit_or_predict_performed": False,
    }
    _write_exclusive(output / "verification_summary.json", _json_bytes(result))
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--test-evidence", type=Path, required=True,
                        help="Real PASS summary: results/M5_demo/<run-id>/summary.json")
    arguments = parser.parse_args()
    result = package_handover(arguments.project_root, arguments.test_evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
