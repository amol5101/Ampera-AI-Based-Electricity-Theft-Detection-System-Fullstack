"""Automated API smoke tests for Ampera FastAPI backend (v1.1 full-dataset architecture)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

_TMP_DB = Path(tempfile.gettempdir()) / "ampera_test_cases_v11.db"
os.environ["AMPERA_DB_PATH"] = str(_TMP_DB)

from fastapi.testclient import TestClient  # noqa: E402
import api  # noqa: E402


def _mock_predict_dataframe(df: pd.DataFrame, bundle: dict, threshold_override: float | None = None):
    thr = float(threshold_override if threshold_override is not None else bundle["threshold"])
    reading_cols = [c for c in df.columns if c not in {"CONS_NO", "FLAG"}]
    if not reading_cols:
        raise ValueError("No daily consumption columns found.")
    cleaned = df[reading_cols].apply(pd.to_numeric, errors="coerce")
    scores = np.linspace(0.92, 0.12, len(df))
    flags = (scores >= thr).astype(int)
    tiers = [
        "High" if (f == 1 and s >= 0.80) else "Medium" if f == 1 else "Low"
        for s, f in zip(scores, flags)
    ]
    statuses = ["Review recommended" if f == 1 else "Not flagged" for f in flags]
    ids = df["CONS_NO"].astype(str).tolist() if "CONS_NO" in df.columns else [f"M{i}" for i in range(len(df))]
    results = pd.DataFrame(
        {
            "row_index": df.index.to_list(),
            "consumer_id": ids,
            "risk_score": np.round(scores, 4),
            "predicted_flag": flags,
            "risk_tier": tiers,
            "review_status": statuses,
            "key_indicators": ["Elevated missing readings (40%); Sudden drop" for _ in range(len(df))],
            "mean_kwh": np.round(cleaned.mean(axis=1).fillna(0).to_numpy(), 2),
            "median_kwh": np.round(cleaned.median(axis=1).fillna(0).to_numpy(), 2),
            "zero_day_pct": np.round((cleaned == 0).mean(axis=1).to_numpy() * 100, 1),
            "half_change_pct": np.full(len(df), -25.0),
        }
    )
    return results, cleaned, reading_cols


class TestAmperaAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _TMP_DB.exists():
            _TMP_DB.unlink()
        cls.mock_bundle = {
            "model_name": "HistGradientBoosting",
            "dataset_file": "data set.csv",
            "training_date_range": "2014-01-01 to 2016-10-31",
            "threshold": 0.70,
            "metrics": {"test_pr_auc": 0.3609, "test_roc_auc": 0.8079, "test_f1": 0.375, "top_5pct_lift": 5.38},
        }
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        if _TMP_DB.exists():
            _TMP_DB.unlink()

    def test_health_and_home(self):
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Ampera", home.text)

    def test_compact_summary_pagination_rethreshold_and_case(self):
        csv_text = (
            "CONS_NO,FLAG,2014/1/1,2014/1/2,2014/1/3\n"
            "M001,1,10.5,,0.0\n"
            "M002,0,8.2,8.4,8.1\n"
            "M003,0,5.0,4.8,5.1\n"
            "M004[test],0,4.0,4.1,4.2\n"
        )
        with (
            patch.object(api, "get_bundle", return_value=self.mock_bundle),
            patch.object(api, "predict_dataframe", side_effect=_mock_predict_dataframe) as mock_pred,
        ):
            r = self.client.post(
                "/api/score/upload",
                files={"file": ("sample.csv", csv_text.encode("utf-8"), "text/csv")},
                data={"threshold": "0.60"},
            )
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual(mock_pred.call_count, 1)
            self.assertEqual(body["kpis"]["total"], 4)
            self.assertEqual(body["fleet_curve"]["dates"], ["2014-01-01", "2014-01-02", "2014-01-03"])
            self.assertNotIn("meters", body)  # No full-dataset JSON dump
            self.assertIn("histogram", body)
            self.assertIn("dropdown_meters", body)
            self.assertIn("timings_ms", body)
            self.assertEqual(sum(body["histogram"]["flagged"]) + sum(body["histogram"]["normal"]), 4)
            self.assertIsNotNone(body["ground_truth"])

            # Cached rethreshold MUST NOT re-run predict_dataframe
            rt = self.client.post("/api/score/rethreshold?threshold=0.35")
            self.assertEqual(rt.status_code, 200)
            self.assertEqual(mock_pred.call_count, 1)
            self.assertEqual(rt.json()["kpis"]["flagged"], 3)

            # Server-side pagination + regex-safe literal search
            q = self.client.get("/api/meters?scope=all&search=[test]&sort_by=risk_tier&sort_dir=desc")
            self.assertEqual(q.status_code, 200)
            self.assertEqual(q.json()["total"], 1)
            self.assertEqual(q.json()["items"][0]["consumer_id"], "M004[test]")

            # Meter detail preserves missing reading as null (not 0)
            m = self.client.get("/api/meter/M001?smooth=false")
            self.assertEqual(m.status_code, 200)
            self.assertIsNone(m.json()["meter_kwh"][1])
            self.assertEqual(m.json()["missing_days"], 1)

            # Save case log & query scope=with_notes
            c = self.client.patch(
                "/api/cases/M001",
                json={"status": "Faulty Meter", "notes": "Loose CT clamp suspected"},
            )
            self.assertEqual(c.status_code, 200)
            wn = self.client.get("/api/meters?scope=with_notes")
            self.assertEqual(wn.status_code, 200)
            self.assertEqual(wn.json()["total"], 1)

            # Export CSV includes all rows + case log
            exp = self.client.get("/api/export/csv?scope=flagged")
            self.assertEqual(exp.status_code, 200)
            self.assertIn("Faulty Meter", exp.text)

    def test_empty_upload_returns_400(self):
        with patch.object(api, "get_bundle", return_value=self.mock_bundle):
            r = self.client.post(
                "/api/score/upload",
                files={"file": ("empty.csv", b"", "text/csv")},
            )
            self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
