import unittest
import numpy as np
import pandas as pd

from src.compare_models import create_model
from src.features import build_features
from src.predict import predict_dataframe
from src.preprocess import clean_readings, get_sorted_reading_columns


def make_sample(n_rows=100, n_days=30):
    rng = np.random.default_rng(42)
    dates = [f"{d.year}/{d.month}/{d.day}" for d in pd.date_range("2014-01-01", periods=n_days)]
    flags = np.array([1] * 12 + [0] * (n_rows - 12))
    rng.shuffle(flags)
    mat = np.clip(rng.uniform(8, 24, (n_rows, 1)) + rng.normal(0, 2, (n_rows, n_days)), 0, None)
    for i in np.where(flags == 1)[0]:
        mat[i, n_days // 2 :] *= 0.2
        mat[i, n_days // 2 : n_days // 2 + 6] = 0.0
    mat[0, 2] = -5.0
    mat[1, 3] = np.nan
    df = pd.DataFrame({"CONS_NO": [f"C{i}" for i in range(n_rows)], "FLAG": flags})
    for j, d in enumerate(reversed(dates)):
        df[d] = mat[:, n_days - 1 - j]
    return df


class TestPipeline(unittest.TestCase):
    def test_date_sort_and_clean(self):
        df = make_sample(20, 25)
        cols, _, fmt = get_sorted_reading_columns(df)
        self.assertEqual(fmt, "%Y/%m/%d")
        self.assertEqual(cols[0], "2014/1/1")
        self.assertEqual(cols[-1], "2014/1/25")
        self.assertEqual(int((clean_readings(df, cols) < 0).sum().sum()), 0)

    def test_end_to_end_predict(self):
        df = make_sample(120, 30)
        cols, dates, _ = get_sorted_reading_columns(df)
        cleaned = clean_readings(df, cols)
        X = build_features(df, cols, parsed_dates=dates, cleaned=cleaned)
        model = create_model("HistGradientBoosting").fit(X, df["FLAG"])
        bundle = {"model": model, "threshold": 0.5, "feature_columns": X.columns.tolist()}
        res, c_out, _ = predict_dataframe(df.drop(columns=["FLAG"]).iloc[:15], bundle)
        self.assertEqual(len(res), 15)
        self.assertEqual(c_out.shape, (15, 30))
        self.assertTrue(res["risk_score"].between(0.0, 1.0).all())

    def test_empty_raises(self):
        empty = pd.DataFrame(columns=["CONS_NO", "2014/1/1", "2014/1/2"])
        with self.assertRaises(ValueError):
            predict_dataframe(empty, {"model": None, "threshold": 0.5, "feature_columns": []})


if __name__ == "__main__":
    unittest.main()
