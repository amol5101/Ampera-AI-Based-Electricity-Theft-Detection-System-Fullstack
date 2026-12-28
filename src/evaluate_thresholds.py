import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import TEST_PREDICTIONS_PATH

df = pd.read_csv(TEST_PREDICTIONS_PATH)
y_true = df["actual_FLAG"].to_numpy(dtype=int)
scores = df["risk_score_FLAG_1"].to_numpy(dtype=float)

print("\nThreshold | Flagged% | Precision | Recall | F1")
print("-" * 48)
for thr in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    p = (scores >= thr).astype(int)
    print(f"{thr:9.2f} | {p.mean()*100:7.1f}% | {precision_score(y_true, p, zero_division=0):9.3f} | {recall_score(y_true, p, zero_division=0):6.3f} | {f1_score(y_true, p, zero_division=0):.3f}")

print("\nTop K% | Meters | Hits | Precision@K | Recall@K | Lift")
print("-" * 58)
order = np.argsort(scores)[::-1]
tot = int(y_true.sum())
prev = tot / max(len(y_true), 1)
for frac in [0.01, 0.02, 0.05, 0.10, 0.15]:
    k = max(1, int(round(len(y_true) * frac)))
    hits = int(y_true[order[:k]].sum())
    pk = hits / k
    print(f"{frac*100:5.0f}% | {k:6,d} | {hits:4,d} | {pk:11.3f} | {hits/max(tot,1):8.3f} | {pk/max(prev,1e-9):4.2f}x")
