"""Compare winning model with vs. without missing-data features (viva ablation check)."""

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.compare_models import create_model
from src.config import RANDOM_STATE, resolve_dataset_path
from src.features import build_features
from src.preprocess import clean_readings, load_training_dataset

MISSING_COLS = ["missing_reading_ratio", "longest_missing_streak_ratio"]


def main():
    df, y, cols, dates, _ = load_training_dataset(resolve_dataset_path())
    X = build_features(df, cols, parsed_dates=dates, cleaned=clean_readings(df, cols))
    tr, tmp = train_test_split(df.index, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
    _, te = train_test_split(tmp, test_size=0.50, random_state=RANDOM_STATE, stratify=y.loc[tmp])

    for label, drop in [("All 26 features", []), ("Without missing-data features", MISSING_COLS)]:
        X_sub = X.drop(columns=drop, errors="ignore")
        m = create_model("HistGradientBoosting").fit(X_sub.loc[tr], y.loc[tr])
        s = m.predict_proba(X_sub.loc[te])[:, 1]
        print(f"{label:<32} | Test PR-AUC: {average_precision_score(y.loc[te], s):.4f} | ROC-AUC: {roc_auc_score(y.loc[te], s):.4f}")


if __name__ == "__main__":
    main()
