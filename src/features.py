from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.preprocess import clean_readings


def _max_streak(mask: np.ndarray) -> np.ndarray:
    cur = np.zeros(mask.shape[0], dtype=np.int32)
    best = np.zeros(mask.shape[0], dtype=np.int32)
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best.astype(np.float32)


def _safe_stat(arr: np.ndarray, fn, min_valid: int = 1, **kwargs) -> np.ndarray:
    out = np.full(arr.shape[0], np.nan, dtype=np.float32)
    ok = np.sum(~np.isnan(arr), axis=1) >= min_valid
    if np.any(ok):
        out[ok] = fn(arr[ok], axis=1, **kwargs).astype(np.float32)
    return out


def build_features(
    df: pd.DataFrame,
    reading_cols: list[str],
    parsed_dates: Optional[list[Optional[date]]] = None,
    cleaned: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    rdf = cleaned if cleaned is not None else clean_readings(df, reading_cols)
    arr = rdf.to_numpy(dtype=np.float32, copy=False)
    n_rows, n_days = arr.shape

    is_nan = np.isnan(arr)
    is_valid = ~is_nan
    is_zero = is_valid & (arr == 0.0)
    valid_cnt = np.where(is_valid.sum(axis=1) > 0, is_valid.sum(axis=1), np.nan).astype(np.float32)

    mean_v = _safe_stat(arr, np.nanmean)
    med_v = _safe_stat(arr, np.nanmedian)
    std_v = _safe_stat(arr, np.nanstd, min_valid=2, ddof=1)
    min_v = _safe_stat(arr, np.nanmin)
    max_v = _safe_stat(arr, np.nanmax)
    q25 = _safe_stat(arr, np.nanquantile, q=0.25)
    q75 = _safe_stat(arr, np.nanquantile, q=0.75)
    q90 = _safe_stat(arr, np.nanquantile, q=0.90)

    zero_ratio = is_zero.sum(axis=1) / valid_cnt
    miss_ratio = is_nan.mean(axis=1).astype(np.float32)
    zero_streak_ratio = _max_streak(is_zero) / max(n_days, 1)
    miss_streak_ratio = _max_streak(is_nan) / max(n_days, 1)

    cv = np.clip(std_v / (np.abs(mean_v) + 1.0), 0.0, 50.0)
    spike = np.clip(max_v / (np.abs(med_v) + 1.0), 0.0, 200.0)
    low_ratio = (is_valid & (med_v[:, None] > 0.5) & (arr < (0.2 * med_v)[:, None])).sum(axis=1) / valid_cnt

    mid = max(n_days // 2, 1)
    h1, h2 = arr[:, :mid], arr[:, mid:] if mid < n_days else arr
    h1_med, h2_med = _safe_stat(h1, np.nanmedian), _safe_stat(h2, np.nanmedian)
    rel_change = np.clip((h2_med - h1_med) / (np.abs(h1_med) + 1.0), -20.0, 20.0)

    h1_z = ((~np.isnan(h1)) & (h1 == 0.0)).sum(axis=1) / np.where((~np.isnan(h1)).sum(axis=1) > 0, (~np.isnan(h1)).sum(axis=1), np.nan)
    h2_z = ((~np.isnan(h2)) & (h2 == 0.0)).sum(axis=1) / np.where((~np.isnan(h2)).sum(axis=1) > 0, (~np.isnan(h2)).sum(axis=1), np.nan)

    edges = np.linspace(0, n_days, 5, dtype=int)
    q_meds = [_safe_stat(arr[:, edges[i] : max(edges[i + 1], edges[i] + 1)], np.nanmedian) for i in range(4)]
    q_stack = np.vstack(q_meds).T
    q_max, q_min = _safe_stat(q_stack, np.nanmax), _safe_stat(q_stack, np.nanmin)
    period_drop = np.clip((q_max - q_min) / (np.abs(q_max) + 1.0), 0.0, 1.0)
    recent_vs_all = np.clip((q_meds[3] + 1.0) / (np.abs(med_v) + 1.0), 0.0, 20.0)

    diffs = np.diff(arr, axis=1) if n_days >= 2 else np.full((n_rows, 1), np.nan, dtype=np.float32)
    norm_vol = np.clip(_safe_stat(np.abs(diffs), np.nanmean) / (np.abs(med_v) + 1.0), 0.0, 50.0)
    max_drop = np.clip(-_safe_stat(diffs, np.nanmin) / (np.abs(med_v) + 1.0), -10.0, 200.0)

    wd_we = np.full(n_rows, np.nan, dtype=np.float32)
    if parsed_dates and len(parsed_dates) == n_days:
        wd = [i for i, d in enumerate(parsed_dates) if d is not None and d.weekday() < 5]
        we = [i for i, d in enumerate(parsed_dates) if d is not None and d.weekday() >= 5]
        if wd and we:
            wd_we = np.clip((_safe_stat(arr[:, wd], np.nanmedian) + 1.0) / (np.abs(_safe_stat(arr[:, we], np.nanmedian)) + 1.0), 0.0, 20.0)

    nz_med = _safe_stat(np.where(is_zero, np.nan, arr), np.nanmedian)

    return pd.DataFrame(
        {
            "mean_consumption": mean_v,
            "median_consumption": med_v,
            "std_consumption": std_v,
            "min_consumption": min_v,
            "max_consumption": max_v,
            "q25_consumption": q25,
            "q75_consumption": q75,
            "q90_consumption": q90,
            "iqr_consumption": q75 - q25,
            "nonzero_median": nz_med,
            "coeff_variation": cv,
            "spike_ratio": spike,
            "zero_reading_ratio": zero_ratio,
            "missing_reading_ratio": miss_ratio,
            "longest_zero_streak_ratio": zero_streak_ratio,
            "longest_missing_streak_ratio": miss_streak_ratio,
            "low_usage_ratio": low_ratio,
            "first_half_median": h1_med,
            "second_half_median": h2_med,
            "relative_half_change": rel_change,
            "zero_ratio_shift": (h2_z - h1_z).astype(np.float32),
            "period_drop_ratio": period_drop,
            "recent_vs_overall_ratio": recent_vs_all,
            "norm_daily_volatility": norm_vol,
            "max_daily_drop_ratio": max_drop,
            "weekday_weekend_ratio": wd_we,
        },
        index=df.index,
    )


def explain_anomalies(row: pd.Series) -> str:
    reasons = []
    if pd.notna(row["zero_reading_ratio"]) and row["zero_reading_ratio"] >= 0.25:
        reasons.append(f"High zero-usage days ({row['zero_reading_ratio'] * 100:.0f}%)")
    if pd.notna(row["longest_zero_streak_ratio"]) and row["longest_zero_streak_ratio"] >= 0.15:
        reasons.append(f"Long zero streak ({row['longest_zero_streak_ratio'] * 100:.0f}% of window)")
    if pd.notna(row["relative_half_change"]) and row["relative_half_change"] <= -0.35:
        reasons.append(f"Sharp second-half drop ({row['relative_half_change'] * 100:.0f}%)")
    if pd.notna(row["period_drop_ratio"]) and row["period_drop_ratio"] >= 0.60:
        reasons.append(f"Large multi-period drop ({row['period_drop_ratio'] * 100:.0f}% from peak)")
    if pd.notna(row["missing_reading_ratio"]) and row["missing_reading_ratio"] >= 0.20:
        reasons.append(f"Elevated missing readings ({row['missing_reading_ratio'] * 100:.0f}%)")
    if pd.notna(row["spike_ratio"]) and row["spike_ratio"] >= 8.0:
        reasons.append(f"Extreme spikes ({row['spike_ratio']:.1f}x median)")
    return "; ".join(reasons[:3]) if reasons else "Multi-feature pattern deviation (review curve)"
