from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"
SEED = 42

for p in [RAW, PROCESSED, FIGURES, MODELS]:
    p.mkdir(parents=True, exist_ok=True)