"""Validate notebook 04 and exercise one small TRAIN-only B pipeline.

No official six-experiment run or M4 TEST prediction is performed here.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ["JAVA_HOME"] = "E:\\"
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    if Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve():
        raise RuntimeError("Select the official checkout's new .venv")
    import nbformat
    from scripts.run_ml_drafts import create_training_spark
    from src.official_training import load_locked_m4, build_official_plan, run_minimal_smoke, close_data

    notebook = nbformat.read(ROOT / "notebooks/04_cross_validation.ipynb", as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    executed = 0
    counts = []
    for cell in code_cells:
        ast.parse(cell.source)
        if any(output.output_type == "error" for output in cell.outputs):
            raise AssertionError("Notebook04 contains a saved error output")
        if cell.execution_count is not None:
            if isinstance(cell.execution_count, bool) or cell.execution_count <= 0:
                raise AssertionError("Executed notebook cells need positive execution counts")
            executed += 1
            counts.append(cell.execution_count)
        elif cell.outputs:
            raise AssertionError("Saved output must have a real execution count")
    if counts != sorted(set(counts)):
        raise AssertionError("Notebook04 execution counts must be unique and ordered")
    source = "\n".join(cell.source for cell in code_cells)
    for forbidden in ("train_test_split", "stratified_account_split", ".overwrite("):
        if forbidden in source:
            raise AssertionError(f"Forbidden operation in notebook04: {forbidden}")
    assignments = [node for cell in code_cells for node in ast.walk(ast.parse(cell.source))
                   if isinstance(node, ast.Assign)]
    official_flags = [node.value for node in assignments if any(
        isinstance(target, ast.Name) and target.id == "RUN_OFFICIAL" for target in node.targets)]
    smoke_flags = [node.value for node in assignments if any(
        isinstance(target, ast.Name) and target.id == "RUN_MINIMAL_SMOKE" for target in node.targets)]
    if (len(official_flags) != 1 or not isinstance(official_flags[0], ast.Constant)
            or official_flags[0].value is not False):
        raise AssertionError("Official training must default to disabled")
    if (len(smoke_flags) != 1 or not isinstance(smoke_flags[0], ast.Constant)
            or smoke_flags[0].value is not True):
        raise AssertionError("TRAIN-only minimal smoke must default to enabled")
    for name in ("src/models.py", "src/evaluate.py", "src/splits.py", "src/official_training.py"):
        ast.parse((ROOT / name).read_text(encoding="utf-8"))
    print(f"NOTEBOOK04 VALID: {len(code_cells)} code cells; {executed} executed; no saved errors; formal execution disabled", flush=True)
    spark = data = None
    try:
        spark = create_training_spark(ROOT, Path("E:/"))
        data = load_locked_m4(spark, ROOT, seed=42)
        plan = build_official_plan(data)
        names = [experiment["name"] for experiment in plan["experiments"]]
        if len(names) != 6 or set(names) != {"LR_A", "DT_A", "RF_A", "LR_B", "DT_B", "RF_B"}:
            raise AssertionError(f"Incorrect official experiments: {names}")
        print("OFFICIAL PLAN FROZEN BEFORE TEST:", plan["digest"], flush=True)
        for experiment in plan["experiments"]:
            print(experiment["name"], experiment["grid"], flush=True)
        result = run_minimal_smoke(data)
        print("NOTEBOOK04 TRAIN-ONLY SMOKE:", json.dumps(result, ensure_ascii=False, default=str), flush=True)
        return 0 if result["status"] == "PASS" else 1
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if data is not None:
            close_data(data)
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
