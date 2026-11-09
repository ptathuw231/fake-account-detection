"""Predict precomputed feature CSVs using the locked, already trained RF_B.

Run with the official repository's .venv. Input must contain the 20 contract
features (optional id/group/label); a profile URL alone is not feature data.
No training, model selection or official TEST evaluation is performed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import MODEL_RUN_ID, load_predictor, read_feature_csv, validate_features


def output_path(value: Path | None) -> Path:
    demo_root = (ROOT / "results" / "demo").resolve()
    if value is None:
        token = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        destination = demo_root / token / "predictions.csv"
    else:
        destination = value.resolve()
    if not destination.is_relative_to(demo_root) or destination.suffix.lower() != ".csv":
        raise ValueError("--output phải là file .csv trong results/demo/; không ghi vào data, models hoặc kết quả M4.")
    if destination.exists():
        raise FileExistsError(f"Không ghi đè file đã tồn tại: {destination}")
    return destination


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV chứa 20 đặc trưng đã tính trước")
    parser.add_argument("--output", type=Path, help="File mới dưới results/demo/; mặc định dùng thư mục run riêng")
    args = parser.parse_args()
    predictor = None
    result = {"status": "FAIL", "model_run_id": MODEL_RUN_ID}
    try:
        destination = output_path(args.output)
        features = validate_features(read_feature_csv(args.input))
        predictor = load_predictor(ROOT)
        predictions = predictor.predict(features)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8-sig", newline="") as stream:
            predictions.to_csv(stream, index=False)
        result.update({"status": "PASS", "rows": len(predictions), "input": str(args.input.resolve()),
                       "output": str(destination), "feature_count": len(predictor.features),
                       "prediction_counts": {str(int(label)): int(count) for label, count in predictions["prediction"].value_counts().items()},
                       "probabilities": "Uncalibrated Random Forest votes; not certainty scores",
                       "scope": "SAVED_MODEL_INFERENCE_ONLY_NO_TRAIN_NO_OFFICIAL_TEST_SCORING"})
    except Exception as exc:
        result.update({"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        if predictor is not None:
            try:
                predictor.close()
            except Exception as exc:
                result.update({"status": "FAIL", "cleanup_error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
