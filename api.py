"""Ampera — FastAPI backend optimized for full-size smart-meter CSV datasets."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import COMPARISON_PATH, DEMO_SAMPLE_PATH, TARGET_COL
from src.predict import load_model_bundle, predict_dataframe

try:
    import pyarrow  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

logger = logging.getLogger("ampera")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
DB_PATH = Path(os.environ.get("AMPERA_DB_PATH", str(ROOT / "ampera_cases.db")))
MAX_UPLOAD_BYTES = int(os.environ.get("AMPERA_MAX_UPLOAD_MB", "250")) * 1024 * 1024
DROPDOWN_LIMIT = 500
HISTOGRAM_BINS = 25

CaseStatus = Literal[
    "Pending Review",
    "Field Verified - Theft",
    "Faulty Meter",
    "False Alarm",
]

SortCol = Literal[
    "consumer_id",
    "risk_score",
    "risk_tier",
    "review_status",
    "mean_kwh",
    "zero_day_pct",
    "half_change_pct",
]

TIER_RANK = {"High": 3, "Medium": 2, "Low": 1}

app = FastAPI(
    title="Ampera — AI-Based Electricity Theft Detection API",
    description=(
        "REST API serving smart-meter anomaly screening predictions from the trained "
        "HistGradientBoosting model on the SGCC benchmark. Optimized for full-size "
        "datasets using streamed CSV parsing, cached float32 arrays, server-side "
        "histogram binning, and paginated meter queries."
    ),
    version="1.1.0",
)

BUNDLE: dict[str, Any] | None = None
BUNDLE_LOCK = threading.Lock()
SESSION_LOCK = threading.Lock()
LAST_SESSION: dict[str, Any] = {}


def get_bundle() -> dict[str, Any]:
    global BUNDLE
    with BUNDLE_LOCK:
        if BUNDLE is None:
            BUNDLE = load_model_bundle()
        return BUNDLE


class FileTooLargeError(ValueError):
    """Raised when an uploaded CSV exceeds MAX_UPLOAD_BYTES."""


# ---------------------------------------------------------------------------
# SQLite Case Log (persists locally; resets on ephemeral free cloud tiers)
# ---------------------------------------------------------------------------
def _init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meter_cases (
                consumer_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


_init_db()


def _get_all_cases() -> dict[str, dict[str, str]]:
    if not DB_PATH.exists():
        _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT consumer_id, status, notes, updated_at FROM meter_cases"
        ).fetchall()
    return {
        row["consumer_id"]: {
            "consumer_id": row["consumer_id"],
            "status": row["status"],
            "notes": row["notes"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    }


def _upsert_case(consumer_id: str, status: str, notes: str) -> dict[str, str]:
    if not DB_PATH.exists():
        _init_db()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO meter_cases (consumer_id, status, notes, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(consumer_id) DO UPDATE SET
                status = excluded.status,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (consumer_id, status, notes, ts),
        )
        conn.commit()
    return {
        "consumer_id": consumer_id,
        "status": status,
        "notes": notes,
        "updated_at": ts,
    }


class CaseUpdatePayload(BaseModel):
    status: CaseStatus = "Pending Review"
    notes: str = Field(default="", max_length=1000)


# ---------------------------------------------------------------------------
# Helpers: strict JSON, streaming CSV read, fast numpy stats & binning
# ---------------------------------------------------------------------------
def _df_to_safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a small DataFrame slice to JSON-safe dicts (NaN/Inf -> None)."""
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records"))


def _series_to_safe_list(values: np.ndarray | pd.Series, decimals: int = 2) -> list[float | None]:
    arr = np.asarray(values, dtype=float)
    return [round(float(v), decimals) if np.isfinite(v) else None for v in arr]


def _normalize_dates(cols: list[str]) -> list[str]:
    parsed = pd.to_datetime(pd.Series(cols), format="mixed", errors="coerce")
    if parsed.notna().mean() >= 0.8:
        return [d.strftime("%Y-%m-%d") if pd.notna(d) else str(orig) for d, orig in zip(parsed, cols)]
    return [str(c) for c in cols]


def _downsample_xy(
    x_list: list[str], y_arrays: list[np.ndarray], max_points: int = 180
) -> tuple[list[str], list[np.ndarray]]:
    n = len(x_list)
    if n <= max_points:
        return x_list, y_arrays
    step = max(1, n // max_points)
    xs = x_list[::step]
    ys = [
        pd.Series(arr, dtype=float).rolling(step, min_periods=1).mean().to_numpy()[::step]
        for arr in y_arrays
    ]
    return xs, ys


def _build_histogram(scores: np.ndarray, flags: np.ndarray, n_bins: int = HISTOGRAM_BINS) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    clipped = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    flag_mask = np.asarray(flags, dtype=np.int8) == 1
    valid = np.isfinite(clipped)

    flagged_counts, _ = np.histogram(clipped[valid & flag_mask], bins=edges)
    normal_counts, _ = np.histogram(clipped[valid & ~flag_mask], bins=edges)
    centers = [round(float(c), 4) for c in (edges[:-1] + edges[1:]) / 2.0]
    return {
        "bin_centers": centers,
        "bin_width": round(1.0 / n_bins, 4),
        "flagged": flagged_counts.tolist(),
        "normal": normal_counts.tolist(),
    }


def _compute_gt_from_arrays(
    y_true: np.ndarray | None,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    cached_pr_auc: float | None = None,
) -> dict[str, Any] | None:
    if y_true is None:
        return None
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)
    ys = np.asarray(y_score, dtype=float)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    if cached_pr_auc is None and len(np.unique(yt)) == 2:
        cached_pr_auc = round(float(average_precision_score(yt, ys)), 4)
    return {
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "pr_auc": cached_pr_auc,
        "positive_count": int(yt.sum()),
        "total_count": int(len(yt)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _extract_ground_truth_vector(input_df: pd.DataFrame, row_indices: pd.Index | pd.Series) -> np.ndarray | None:
    if TARGET_COL not in input_df.columns:
        return None
    y_raw = pd.to_numeric(input_df.loc[row_indices, TARGET_COL], errors="coerce")
    if y_raw.isna().any() or not set(y_raw.unique()).issubset({0, 1}):
        return None
    return y_raw.astype(np.int8).to_numpy()


def _safe_read_csv_stream(file_obj: BinaryIO) -> pd.DataFrame:
    """Stream directly from UploadFile's disk-backed SpooledTemporaryFile without full-bytes copy."""
    file_obj.seek(0, os.SEEK_END)
    size = file_obj.tell()
    file_obj.seek(0)

    if size == 0:
        raise ValueError("The uploaded CSV file is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise FileTooLargeError(
            f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
        )

    if _HAS_PYARROW:
        try:
            df = pd.read_csv(file_obj, engine="pyarrow")
            return df
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file is empty.") from exc
        except Exception:
            # Fall back cleanly to the forgiving C parser for non-standard CSVs
            file_obj.seek(0)

    try:
        return pd.read_csv(file_obj, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc


def _read_csv_path(path: Path) -> pd.DataFrame:
    if _HAS_PYARROW:
        try:
            return pd.read_csv(path, engine="pyarrow")
        except Exception:
            pass
    return pd.read_csv(path, low_memory=False)


def _build_summary_payload(
    *,
    source_name: str,
    threshold: float,
    results: pd.DataFrame,
    date_span: str,
    num_days: int,
    chart_dates: list[str],
    chart_mean: np.ndarray,
    gt_eval: dict[str, Any] | None,
    timings_ms: dict[str, int] | None = None,
) -> dict[str, Any]:
    total = int(len(results))
    flags = results["predicted_flag"].to_numpy(dtype=np.int8)
    scores = results["risk_score"].to_numpy(dtype=float)
    flagged_count = int(flags.sum())

    tier_series = results["risk_tier"]
    tier_counts = {
        "High": int((tier_series == "High").sum()),
        "Medium": int((tier_series == "Medium").sum()),
        "Low": int((tier_series == "Low").sum()),
    }

    # Only send the top DROPDOWN_LIMIT meters for the Meter Inspector <select>.
    # All meters remain searchable, sortable, and exportable via /api/meters & /api/export/csv.
    top_df = results.head(DROPDOWN_LIMIT)[["consumer_id", "risk_score", "risk_tier"]]
    dropdown_meters = _df_to_safe_records(top_df)

    payload: dict[str, Any] = {
        "source_name": source_name,
        "threshold": round(float(threshold), 2),
        "kpis": {
            "total": total,
            "flagged": flagged_count,
            "high_risk": tier_counts["High"],
            "flagged_rate": round(flagged_count / max(total, 1) * 100, 1),
        },
        "tier_counts": tier_counts,
        "date_span": date_span,
        "num_days": num_days,
        "fleet_curve": {
            "dates": chart_dates,
            "mean_kwh": _series_to_safe_list(chart_mean, decimals=2),
        },
        "histogram": _build_histogram(scores, flags),
        "ground_truth": gt_eval,
        "dropdown_meters": dropdown_meters,
        "dropdown_limit": DROPDOWN_LIMIT,
    }
    if timings_ms is not None:
        payload["timings_ms"] = timings_ms
    return payload


def _score_and_store(
    df: pd.DataFrame,
    source_name: str,
    threshold: float,
    parse_ms: int = 0,
) -> dict[str, Any]:
    if df.empty:
        raise ValueError("The CSV contains headers but zero customer rows.")
    if not (0.05 <= threshold <= 0.95):
        raise ValueError("Threshold must be between 0.05 and 0.95.")

    t_score0 = time.perf_counter()
    bundle = get_bundle()
    results, cleaned, reading_cols = predict_dataframe(df, bundle, threshold_override=threshold)
    # Keep results ordered highest risk first so top slice & default queue match
    results = results.sort_values("risk_score", ascending=False).reset_index(drop=True)
    score_ms = int((time.perf_counter() - t_score0) * 1000)

    t_agg0 = time.perf_counter()
    y_true = _extract_ground_truth_vector(df, results["row_index"])
    cached_pr_auc = (
        round(float(average_precision_score(y_true, results["risk_score"].to_numpy())), 4)
        if y_true is not None and len(np.unique(y_true)) == 2
        else None
    )
    gt_eval = _compute_gt_from_arrays(
        y_true,
        results["predicted_flag"].to_numpy(),
        results["risk_score"].to_numpy(),
        cached_pr_auc=cached_pr_auc,
    )

    # Capture initial High-tier cutoff from predict_dataframe so cached slider updates stay aligned.
    # (If src/predict.py uses a relative rule instead of a fixed High cutoff, adjust here.)
    high_mask = results["risk_tier"] == "High"
    high_tier_cut = (
        float(results.loc[high_mask, "risk_score"].min()) if high_mask.any() else 0.85
    )

    # Store compact float32 matrix instead of keeping full input_df + float64 DataFrame in RAM
    idx_to_pos = {idx: pos for pos, idx in enumerate(cleaned.index)}
    cleaned_arr = cleaned.to_numpy(dtype=np.float32, copy=False, na_value=np.nan)
    del cleaned

    iso_dates = _normalize_dates(list(reading_cols))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fleet_mean = np.nanmean(cleaned_arr, axis=0)
        fleet_median = np.nanmedian(cleaned_arr, axis=0)

    chart_dates, [chart_mean] = _downsample_xy(iso_dates, [fleet_mean], max_points=180)
    date_span = f"{iso_dates[0]} to {iso_dates[-1]}" if iso_dates else "N/A"
    num_days = len(iso_dates)

    # Stringify consumer_id once for fast server-side filtering
    results["consumer_id"] = results["consumer_id"].astype(str)
    # Precompute lowercase search text once for instant /api/meters substring search
    search_blob = (
        results["consumer_id"] + " " + results["key_indicators"].fillna("").astype(str)
    ).str.lower()
    # Map consumer_id -> row index in results for O(1) lookup
    cid_to_row = {cid: pos for pos, cid in enumerate(results["consumer_id"].tolist())}

    with SESSION_LOCK:
        LAST_SESSION.clear()
        LAST_SESSION["source_name"] = source_name
        LAST_SESSION["results"] = results
        LAST_SESSION["search_blob"] = search_blob
        LAST_SESSION["cid_to_row"] = cid_to_row
        LAST_SESSION["cleaned_arr"] = cleaned_arr
        LAST_SESSION["idx_to_pos"] = idx_to_pos
        LAST_SESSION["iso_dates"] = iso_dates
        LAST_SESSION["fleet_median"] = fleet_median
        LAST_SESSION["chart_dates"] = chart_dates
        LAST_SESSION["chart_mean"] = chart_mean
        LAST_SESSION["date_span"] = date_span
        LAST_SESSION["num_days"] = num_days
        LAST_SESSION["y_true"] = y_true
        LAST_SESSION["cached_pr_auc"] = cached_pr_auc
        LAST_SESSION["high_tier_cut"] = high_tier_cut
        LAST_SESSION["threshold"] = float(threshold)

    agg_ms = int((time.perf_counter() - t_agg0) * 1000)
    timings_ms = {"parse": parse_ms, "score": score_ms, "aggregate": agg_ms, "total": parse_ms + score_ms + agg_ms}
    logger.info(
        "Scored %d meters (%d days) from %s | parse=%dms score=%dms agg=%dms total=%dms pyarrow=%s",
        len(results), num_days, source_name, parse_ms, score_ms, agg_ms, timings_ms["total"], _HAS_PYARROW,
    )

    return _build_summary_payload(
        source_name=source_name,
        threshold=threshold,
        results=results,
        date_span=date_span,
        num_days=num_days,
        chart_dates=chart_dates,
        chart_mean=chart_mean,
        gt_eval=gt_eval,
        timings_ms=timings_ms,
    )


def _process_upload_sync(file_obj: BinaryIO, filename: str, threshold: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = _safe_read_csv_stream(file_obj)
    parse_ms = int((time.perf_counter() - t0) * 1000)
    return _score_and_store(df, filename, threshold, parse_ms=parse_ms)


def _apply_threshold_cached(threshold: float) -> dict[str, Any]:
    """Re-apply threshold in memory using cached risk_score without re-running predict_dataframe."""
    t0 = time.perf_counter()
    with SESSION_LOCK:
        if "results" not in LAST_SESSION:
            raise HTTPException(status_code=404, detail="No dataset loaded yet.")
        results: pd.DataFrame = LAST_SESSION["results"]
        scores = results["risk_score"].to_numpy(dtype=float)
        high_cut = max(float(LAST_SESSION["high_tier_cut"]), float(threshold))

        flags = (scores >= threshold).astype(np.int8)
        tiers = np.where(
            (flags == 1) & (scores >= high_cut),
            "High",
            np.where(flags == 1, "Medium", "Low"),
        )
        statuses = np.where(flags == 1, "Review recommended", "Not flagged")

        results["predicted_flag"] = flags
        results["risk_tier"] = tiers
        results["review_status"] = statuses
        LAST_SESSION["threshold"] = float(threshold)

        gt_eval = _compute_gt_from_arrays(
            LAST_SESSION["y_true"],
            flags,
            scores,
            cached_pr_auc=LAST_SESSION["cached_pr_auc"],
        )
        source_name = LAST_SESSION["source_name"]
        date_span = LAST_SESSION["date_span"]
        num_days = LAST_SESSION["num_days"]
        chart_dates = LAST_SESSION["chart_dates"]
        chart_mean = LAST_SESSION["chart_mean"]

    total_ms = int((time.perf_counter() - t0) * 1000)
    return _build_summary_payload(
        source_name=source_name,
        threshold=threshold,
        results=results,
        date_span=date_span,
        num_days=num_days,
        chart_dates=chart_dates,
        chart_mean=chart_mean,
        gt_eval=gt_eval,
        timings_ms={"parse": 0, "score": 0, "aggregate": total_ms, "total": total_ms},
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "service": "ampera", "pyarrow": _HAS_PYARROW}


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    bundle = get_bundle()
    benchmark: list[dict[str, Any]] = []
    if COMPARISON_PATH.exists():
        benchmark = _df_to_safe_records(pd.read_csv(COMPARISON_PATH))

    raw_metrics = bundle.get("metrics", {}) or {}
    clean_metrics = {
        k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v) else v)
        for k, v in raw_metrics.items()
    }
    return {
        "model_name": bundle.get("model_name", "HistGradientBoosting"),
        "dataset_file": bundle.get("dataset_file", "SGCC"),
        "default_threshold": round(float(bundle.get("threshold", 0.70)), 2),
        "training_date_range": bundle.get("training_date_range", "N/A"),
        "metrics": clean_metrics,
        "benchmark": benchmark,
        "demo_available": DEMO_SAMPLE_PATH.exists(),
    }


@app.post("/api/score/demo")
def score_demo(threshold: float | None = Query(default=None, ge=0.05, le=0.95)) -> JSONResponse:
    if not DEMO_SAMPLE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Demo sample file (data/processed/demo_sample.csv) not found.",
        )
    bundle = get_bundle()
    thr = float(bundle.get("threshold", 0.70)) if threshold is None else float(threshold)
    try:
        t0 = time.perf_counter()
        df = _read_csv_path(DEMO_SAMPLE_PATH)
        parse_ms = int((time.perf_counter() - t0) * 1000)
        payload = _score_and_store(df, DEMO_SAMPLE_PATH.name, thr, parse_ms=parse_ms)
        return JSONResponse(content=payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/score/upload")
async def score_upload(
    file: UploadFile = File(...),
    threshold: float | None = Form(default=None),
) -> JSONResponse:
    bundle = get_bundle()
    thr = float(bundle.get("threshold", 0.70)) if threshold is None else float(threshold)
    if not (0.05 <= thr <= 0.95):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.05 and 0.95.")
    try:
        payload = await run_in_threadpool(
            _process_upload_sync,
            file.file,
            file.filename or "uploaded.csv",
            thr,
        )
        return JSONResponse(content=payload)
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected scoring error: {exc}") from exc


@app.post("/api/score/rethreshold")
def rethreshold_current(threshold: float = Query(..., ge=0.05, le=0.95)) -> JSONResponse:
    """Instant threshold update on the cached scored results (no ML re-run)."""
    return JSONResponse(content=_apply_threshold_cached(float(threshold)))


@app.get("/api/meters")
def list_meters(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    search: str = Query(default="", max_length=120),
    scope: Literal["flagged", "all", "with_notes"] = Query(default="flagged"),
    tier: Literal["all", "High", "Medium", "Low"] = Query(default="all"),
    sort_by: SortCol = Query(default="risk_score"),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
) -> JSONResponse:
    """Server-side filtering, sorting, and pagination across the full dataset."""
    with SESSION_LOCK:
        if "results" not in LAST_SESSION:
            return JSONResponse(
                content={"items": [], "total": 0, "page": 1, "page_size": page_size, "total_pages": 1}
            )
        results: pd.DataFrame = LAST_SESSION["results"]
        search_blob: pd.Series = LAST_SESSION["search_blob"]

        mask = np.ones(len(results), dtype=bool)
        if scope == "flagged":
            mask &= results["predicted_flag"].to_numpy(dtype=np.int8) == 1
        elif scope == "with_notes":
            cases = _get_all_cases()
            if not cases:
                return JSONResponse(
                    content={"items": [], "total": 0, "page": 1, "page_size": page_size, "total_pages": 1}
                )
            mask &= results["consumer_id"].isin(cases.keys()).to_numpy()

        if tier != "all":
            mask &= (results["risk_tier"] == tier).to_numpy()

        q = search.strip().lower()
        if q:
            mask &= search_blob.str.contains(q, regex=False, na=False).to_numpy()

        view = results.loc[mask]
        total_matching = int(len(view))
        if total_matching == 0:
            return JSONResponse(
                content={"items": [], "total": 0, "page": 1, "page_size": page_size, "total_pages": 1}
            )

        ascending = sort_dir == "asc"
        if sort_by == "risk_tier":
            order_vals = view["risk_tier"].map(TIER_RANK).fillna(0).to_numpy()
            order = np.argsort(order_vals, kind="mergesort")
            if not ascending:
                order = order[::-1]
            sorted_view = view.iloc[order]
        else:
            sorted_view = view.sort_values(sort_by, ascending=ascending, kind="mergesort")

        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        safe_page = min(page, total_pages)
        start = (safe_page - 1) * page_size
        page_df = sorted_view.iloc[start : start + page_size].drop(columns=["row_index"], errors="ignore")

    items = _df_to_safe_records(page_df)
    cases_map = _get_all_cases()
    for row in items:
        row["case"] = cases_map.get(str(row.get("consumer_id", "")))

    return JSONResponse(
        content={
            "items": items,
            "total": total_matching,
            "page": safe_page,
            "page_size": page_size,
            "total_pages": total_pages,
        }
    )


@app.get("/api/meter/{consumer_id}")
def get_meter_detail(
    consumer_id: str,
    smooth: bool = Query(default=True, description="Downsample long series for display"),
) -> JSONResponse:
    with SESSION_LOCK:
        if "results" not in LAST_SESSION:
            raise HTTPException(status_code=404, detail="No dataset scored yet.")
        results: pd.DataFrame = LAST_SESSION["results"]
        cid_to_row: dict[str, int] = LAST_SESSION["cid_to_row"]
        cleaned_arr: np.ndarray = LAST_SESSION["cleaned_arr"]
        idx_to_pos: dict[Any, int] = LAST_SESSION["idx_to_pos"]
        iso_dates: list[str] = LAST_SESSION["iso_dates"]
        fleet_median: np.ndarray = LAST_SESSION["fleet_median"]
        source_name: str = LAST_SESSION["source_name"]
        threshold: float = LAST_SESSION["threshold"]

        rpos = cid_to_row.get(consumer_id)
        if rpos is None:
            raise HTTPException(status_code=404, detail=f"Meter '{consumer_id}' not found in active dataset.")

        row_df = results.iloc[[rpos]]
        row_idx = row_df["row_index"].iloc[0]
        arr_pos = idx_to_pos[row_idx]
        meter_series = cleaned_arr[arr_pos].astype(np.float64, copy=True)

    missing_days = int(np.isnan(meter_series).sum())
    total_days = len(meter_series)
    missing_pct = round(missing_days / max(total_days, 1) * 100, 1)

    if smooth and total_days > 220:
        dates_out, [meter_out, median_out] = _downsample_xy(
            iso_dates, [meter_series, fleet_median], max_points=200
        )
    else:
        dates_out, meter_out, median_out = iso_dates, meter_series, fleet_median

    summary = _df_to_safe_records(row_df.drop(columns=["row_index"], errors="ignore"))[0]
    cases = _get_all_cases()

    return JSONResponse(
        content={
            "consumer_id": consumer_id,
            "source_name": source_name,
            "threshold": round(threshold, 2),
            "summary": summary,
            "missing_days": missing_days,
            "total_days": total_days,
            "missing_pct": missing_pct,
            "smoothed": bool(smooth and total_days > 220),
            "dates": dates_out,
            "meter_kwh": _series_to_safe_list(meter_out, decimals=2),
            "fleet_median_kwh": _series_to_safe_list(median_out, decimals=2),
            "case": cases.get(consumer_id),
        }
    )


@app.get("/api/cases")
def list_cases() -> dict[str, Any]:
    return {"cases": list(_get_all_cases().values())}


@app.patch("/api/cases/{consumer_id}")
def update_case(consumer_id: str, payload: CaseUpdatePayload) -> dict[str, str]:
    clean_id = consumer_id.strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="Invalid consumer ID.")
    return _upsert_case(clean_id, payload.status, payload.notes.strip())


@app.get("/api/export/csv")
def export_csv(scope: Literal["flagged", "all"] = Query(default="flagged")) -> Response:
    with SESSION_LOCK:
        if "results" not in LAST_SESSION:
            raise HTTPException(status_code=404, detail="No dataset scored yet.")
        results: pd.DataFrame = LAST_SESSION["results"].copy()

    if scope == "flagged":
        out = results[results["predicted_flag"] == 1].copy()
        filename = "ampera_flagged_meters.csv"
    else:
        out = results
        filename = "ampera_all_predictions.csv"

    cases = _get_all_cases()
    out["inspection_status"] = out["consumer_id"].astype(str).map(
        lambda cid: cases.get(cid, {}).get("status", "Pending Review")
    )
    out["inspection_notes"] = out["consumer_id"].astype(str).map(
        lambda cid: cases.get(cid, {}).get("notes", "")
    )
    drop_cols = [c for c in ["row_index", "predicted_flag"] if c in out.columns]
    csv_bytes = out.drop(columns=drop_cols).to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------------------------
STATIC_DIR = FRONTEND_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found.")
    return FileResponse(index_path)
