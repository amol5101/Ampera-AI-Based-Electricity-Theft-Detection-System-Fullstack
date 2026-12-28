from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "theft_model.joblib"
COMPARISON_PATH = DATA_PROCESSED_DIR / "model_comparison.csv"
TEST_PREDICTIONS_PATH = DATA_PROCESSED_DIR / "test_predictions.csv"
DEMO_SAMPLE_PATH = DATA_PROCESSED_DIR / "demo_sample.csv"

ID_COL = "CONS_NO"
TARGET_COL = "FLAG"
RANDOM_STATE = 42

PREFERRED_NAMES = (
    "sgcc_full.csv",
    "data set.csv",
    "data.csv",
    "sgcc.csv",
    "Electricity_Theft.csv",
)


def resolve_dataset_path(explicit_path: Optional[str] = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = BASE_DIR / p
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")
        return p

    for name in PREFERRED_NAMES:
        cand = DATA_RAW_DIR / name
        if cand.exists():
            return cand

    csvs = sorted(DATA_RAW_DIR.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    raise FileNotFoundError(
        f"Place your SGCC CSV (e.g. 'data set.csv') inside {DATA_RAW_DIR}"
    )
