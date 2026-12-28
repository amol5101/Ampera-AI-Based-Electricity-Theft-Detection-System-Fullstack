from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import ID_COL, TARGET_COL

DATE_FORMATS = ("%Y/%m/%d", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y")


def parse_reading_dates(columns: list[str]) -> tuple[list[Optional[date]], Optional[str]]:
    if not columns:
        return [], None
    best_fmt, best_parsed, best_hits = None, [None] * len(columns), 0
    for fmt in DATE_FORMATS:
        parsed, hits = [], 0
        for col in columns:
            try:
                parsed.append(datetime.strptime(str(col).strip(), fmt).date())
                hits += 1
            except ValueError:
                parsed.append(None)
        if hits > best_hits:
            best_fmt, best_parsed, best_hits = fmt, parsed, hits
            if hits == len(columns):
                break
    if best_hits / len(columns) < 0.80:
        return [None] * len(columns), None
    return best_parsed, best_fmt


def get_sorted_reading_columns(
    df: pd.DataFrame, exclude_columns: Optional[set[str]] = None
) -> tuple[list[str], list[Optional[date]], Optional[str]]:
    excluded = set(exclude_columns or {ID_COL, TARGET_COL})
    raw_cols = [c for c in df.columns if c not in excluded]
    if not raw_cols:
        raise ValueError("No daily reading columns found beyond CONS_NO and FLAG.")
    parsed_dates, fmt = parse_reading_dates(raw_cols)
    if fmt is None:
        return raw_cols, parsed_dates, None
    paired = sorted(
        enumerate(zip(raw_cols, parsed_dates)),
        key=lambda x: (x[1][1] is None, x[1][1] or date.max, x[0]),
    )
    return [x[1][0] for x in paired], [x[1][1] for x in paired], fmt


def clean_readings(df: pd.DataFrame, reading_cols: list[str]) -> pd.DataFrame:
    missing = [c for c in reading_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing reading columns: {', '.join(missing[:8])}")
    readings = df[reading_cols].apply(pd.to_numeric, errors="coerce")
    readings = readings.replace([np.inf, -np.inf], np.nan).mask(lambda s: s < 0)
    return readings.astype("float32")


def load_training_dataset(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    if df.empty or not {ID_COL, TARGET_COL}.issubset(df.columns):
        raise ValueError("CSV must be non-empty and contain CONS_NO and FLAG columns.")
    if df[ID_COL].duplicated().any():
        df = df.drop_duplicates(subset=[ID_COL], keep="first").reset_index(drop=True)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}) or y.nunique() != 2:
        raise ValueError("FLAG must contain valid binary labels 0 and 1.")
    reading_cols, parsed_dates, fmt = get_sorted_reading_columns(df)
    return df, y.astype(int), reading_cols, parsed_dates, fmt
