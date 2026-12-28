from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL, MODEL_PATH, TARGET_COL
from src.features import build_features, explain_anomalies
from src.preprocess import clean_readings, get_sorted_reading_columns


def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 'python -m src.compare_models' first.")
    return joblib.load(MODEL_PATH)


def predict_dataframe(df: pd.DataFrame, bundle: dict, threshold_override: Optional[float] = None):
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")
    reading_cols, parsed_dates, _ = get_sorted_reading_columns(df, exclude_columns={ID_COL, TARGET_COL})
    cleaned = clean_readings(df, reading_cols)
    features = build_features(df, reading_cols, parsed_dates=parsed_dates, cleaned=cleaned)
    X = features.reindex(columns=bundle["feature_columns"])

    thr = float(bundle["threshold"] if threshold_override is None else threshold_override)
    scores = bundle["model"].predict_proba(X)[:, 1]
    preds = (scores >= thr).astype(int)
    high_cut = min(0.95, max(thr + 0.15, thr * 1.25))

    ids = df[ID_COL].astype(str).to_numpy() if ID_COL in df.columns else [f"Meter-{i:05d}" for i in range(1, len(df) + 1)]
    results = pd.DataFrame({
        "row_index": df.index.to_numpy(),
        "consumer_id": ids,
        "risk_score": np.round(scores, 4),
        "risk_tier": ["High" if s >= high_cut else ("Medium" if s >= thr else "Low") for s in scores],
        "predicted_flag": preds,
        "review_status": ["Review recommended" if p == 1 else "Not flagged" for p in preds],
        "key_indicators": [explain_anomalies(features.iloc[i]) if preds[i] == 1 else "Within typical pattern" for i in range(len(df))],
        "mean_kwh": np.round(features["mean_consumption"].to_numpy(), 2),
        "median_kwh": np.round(features["median_consumption"].to_numpy(), 2),
        "zero_day_pct": np.round(features["zero_reading_ratio"].to_numpy() * 100, 1),
        "half_change_pct": np.round(features["relative_half_change"].to_numpy() * 100, 1),
    }).sort_values("risk_score", ascending=False).reset_index(drop=True)
    return results, cleaned, reading_cols
