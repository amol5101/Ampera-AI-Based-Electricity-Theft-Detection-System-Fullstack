import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    COMPARISON_PATH,
    DEMO_SAMPLE_PATH,
    ID_COL,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TEST_PREDICTIONS_PATH,
    resolve_dataset_path,
)
from src.features import build_features
from src.preprocess import clean_readings, load_training_dataset


def create_model(name: str) -> Pipeline:
    if name == "HistGradientBoosting":
        return Pipeline([("clf", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", early_stopping=True,
            random_state=RANDOM_STATE,
        ))])
    if name == "Random Forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample", min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ))])
    if name == "Extra Trees":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(
            n_estimators=250, class_weight="balanced", min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ))])
    if name == "Logistic Regression":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        ))])
    raise ValueError(name)


def choose_threshold(y_true, scores) -> dict:
    best = None
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        p = (scores >= thr).astype(int)
        r = {
            "threshold": float(thr),
            "precision": float(precision_score(y_true, p, zero_division=0)),
            "recall": float(recall_score(y_true, p, zero_division=0)),
            "f1": float(f1_score(y_true, p, zero_division=0)),
        }
        if best is None or (r["f1"], r["precision"]) > (best["f1"], best["precision"]):
            best = r
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    path = resolve_dataset_path(args.data)
    print(f"Loading {path.name}...")
    df, y, reading_cols, parsed_dates, fmt = load_training_dataset(path)
    print(f"Loaded {len(df):,} consumers x {len(reading_cols):,} days (format={fmt}, theft={y.mean()*100:.2f}%)")

    cleaned = clean_readings(df, reading_cols)
    X = build_features(df, reading_cols, parsed_dates=parsed_dates, cleaned=cleaned)
    print(f"Engineered {X.shape[1]} features in {time.perf_counter() - t0:.1f}s")

    train_idx, temp_idx = train_test_split(df.index, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=RANDOM_STATE, stratify=y.loc[temp_idx])

    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_val, y_val = X.loc[val_idx], y.loc[val_idx]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    base_scores = np.clip(
        0.35 * X_val["zero_reading_ratio"].fillna(0)
        + 0.20 * X_val["missing_reading_ratio"].fillna(0)
        + 0.25 * X_val["period_drop_ratio"].fillna(0)
        + 0.20 * (-X_val["relative_half_change"].fillna(0)).clip(0, 1),
        0, 1,
    ).to_numpy()
    base_thr = choose_threshold(y_val, base_scores)
    rows = [{
        "model_name": "Rule-Based Baseline",
        "val_pr_auc": float(average_precision_score(y_val, base_scores)),
        "val_roc_auc": float(roc_auc_score(y_val, base_scores)),
        "threshold": base_thr["threshold"],
        "val_precision": base_thr["precision"],
        "val_recall": base_thr["recall"],
        "val_f1": base_thr["f1"],
        "train_sec": 0.0,
    }]

    print("\n========== VALIDATION BENCHMARK ==========")
    print(f"Rule-Based Baseline      | PR-AUC: {rows[0]['val_pr_auc']:.4f} | ROC-AUC: {rows[0]['val_roc_auc']:.4f} | F1: {rows[0]['val_f1']:.4f}")

    candidates = []
    for name in ["HistGradientBoosting", "Random Forest", "Extra Trees", "Logistic Regression"]:
        ts = time.perf_counter()
        pipe = create_model(name)
        pipe.fit(X_train, y_train)
        sec = round(time.perf_counter() - ts, 1)
        vs = pipe.predict_proba(X_val)[:, 1]
        ti = choose_threshold(y_val, vs)
        ap_v, auc_v = float(average_precision_score(y_val, vs)), float(roc_auc_score(y_val, vs))
        rec = {
            "model_name": name, "val_pr_auc": ap_v, "val_roc_auc": auc_v,
            "threshold": ti["threshold"], "val_precision": ti["precision"],
            "val_recall": ti["recall"], "val_f1": ti["f1"], "train_sec": sec,
        }
        rows.append(rec)
        candidates.append({"pipeline": pipe, **rec})
        print(f"{name:<24} | PR-AUC: {ap_v:.4f} | ROC-AUC: {auc_v:.4f} | F1: {ti['f1']:.4f} @ thr={ti['threshold']:.2f} ({sec}s)")

    best = max(candidates, key=lambda c: c["val_pr_auc"])
    test_scores = best["pipeline"].predict_proba(X_test)[:, 1]
    test_preds = (test_scores >= best["threshold"]).astype(int)
    test_ap = float(average_precision_score(y_test, test_scores))
    test_auc = float(roc_auc_score(y_test, test_scores))

    k = max(1, int(round(len(y_test) * 0.05)))
    top5_hits = int(y_test.to_numpy()[np.argsort(test_scores)[::-1][:k]].sum())
    top5_lift = (top5_hits / k) / max(y_test.mean(), 1e-9)

    print(f"\n========== WINNER: {best['model_name']} (HELD-OUT TEST) ==========")
    print(classification_report(y_test, test_preds, target_names=["Normal (0)", "Theft (1)"], zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, test_preds, labels=[0, 1]))
    print(f"Test ROC-AUC: {test_auc:.4f} | Test PR-AUC: {test_ap:.4f} | Top-5% Lift: {top5_lift:.2f}x")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)

    valid_dates = [d for d in parsed_dates if d is not None]
    span = f"{min(valid_dates)} to {max(valid_dates)}" if valid_dates else f"{len(reading_cols)} days"

    joblib.dump({
        "model": best["pipeline"],
        "model_name": best["model_name"],
        "feature_set": f"Engineered Temporal & Statistical ({X.shape[1]} features)",
        "threshold": best["threshold"],
        "feature_columns": X.columns.tolist(),
        "dataset_file": path.name,
        "training_date_range": span,
        "metrics": {
            "test_pr_auc": round(test_ap, 4),
            "test_roc_auc": round(test_auc, 4),
            "test_f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
            "top_5pct_lift": round(float(top5_lift), 2),
        },
    }, MODEL_PATH)

    pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).to_csv(COMPARISON_PATH, index=False)
    pd.DataFrame({
        ID_COL: df.loc[test_idx, ID_COL].to_numpy(),
        "actual_FLAG": y_test.to_numpy(),
        "predicted_FLAG": test_preds,
        "risk_score_FLAG_1": test_scores,
    }).to_csv(TEST_PREDICTIONS_PATH, index=False)

    n_demo = min(300, len(test_idx))
    demo_idx = test_idx[:n_demo] if n_demo == len(test_idx) else train_test_split(
        test_idx, train_size=n_demo, random_state=RANDOM_STATE, stratify=y_test
    )[0]
    df.loc[demo_idx].drop(columns=[TARGET_COL], errors="ignore").to_csv(DEMO_SAMPLE_PATH, index=False)

    print(f"\nSaved model:       {MODEL_PATH}")
    print(f"Saved demo CSV:    {DEMO_SAMPLE_PATH}")


if __name__ == "__main__":
    main()
