"""Synthetic tree/snapshot fixtures below are tests only, not actual demand forecasts."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from retail_api import EXPECTED_FEATURES, create_app

PROVENANCE = {"source": "SYNTHETIC TEST FIXTURE", "description": "Never a trained retail result or published forecast."}
ARTIFACT = {
    "schema_version": 1, "model_type": "gradient_boosting_regressor",
    "feature_names": EXPECTED_FEATURES, "initial_prediction": 10.0, "learning_rate": 0.5,
    "known_sku_indices": [0, 1],
    "trees": [
        {"children_left": [1, -1, -1], "children_right": [2, -1, -1],
         "feature": [8, -2, -2], "threshold": [5.0, -2, -2], "value": [0, -4, 8]},
        {"children_left": [-1], "children_right": [-1], "feature": [-2], "threshold": [-2.0], "value": [2]},
    ],
    "provenance": PROVENANCE,
}
FEATURES_A = [0, 0, 12, 1, 5, 4, 3, 2, 5, 3, 1, 2]
FEATURES_B = [1, 0, 12, 1, 6, 4, 3, 2, 6, 3, 1, 2]
REPLAY = {
    "schema_version": 1, "provenance": PROVENANCE,
    "rows": [
        {"date": "2025-12-01", "sku_index": 0, "features": FEATURES_A, "actual": 8, "prediction": 9.0, "baseline": 5},
        {"date": "2025-12-01", "sku_index": 1, "features": FEATURES_B, "actual": 12, "prediction": 15.0, "baseline": 13},
    ],
}


class RetailAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.write("model", ARTIFACT)
        self.write("replay", REPLAY)
        self.write("metrics", {"evaluation": {"mae": 2.0}, "provenance": PROVENANCE})

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, value):
        (self.path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")

    def client(self):
        return TestClient(create_app(self.path))

    def test_health_and_metrics(self):
        with self.client() as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["trained_model_served"])
            self.assertFalse(health.json()["live_feed"])
            self.assertEqual(len(health.json()["artifact_sha256"]), 64)
            self.assertEqual(client.get("/v1/metrics").json()["scope"], "historical_evaluation_snapshot")

    def test_prediction_branches_and_float32(self):
        with self.client() as client:
            a = client.post("/predict", json={"features": FEATURES_A}).json()
            b = client.post("/predict", json={"features": FEATURES_B}).json()
            self.assertEqual(a["prediction"], 9)
            self.assertEqual(b["prediction"], 15)
            feature = FEATURES_A.copy()
            feature[8] = 5.00000001  # float32 rounds to 5, sklearn-compatible left branch
            c = client.post("/v1/predict", json={"features": feature}).json()
            self.assertEqual(c["prediction"], 9)

    def test_nonnegative_clipping(self):
        m = copy.deepcopy(ARTIFACT)
        m["initial_prediction"] = -10.0
        self.write("model", m)
        with self.client() as client:
            self.assertEqual(client.post("/predict", json={"features": FEATURES_A}).json()["prediction"], 0)

    def test_invalid_inputs(self):
        with self.client() as client:
            bad = [FEATURES_A[:-1], FEATURES_A + [4]]
            for idx, value in [(0, 2), (0, 0.5), (1, 7), (2, 0), (3, 32), (4, -1), (4, 0.5), (7, True), (11, 10000001), (11, "2")]:
                values = FEATURES_A.copy()
                values[idx] = value
                bad.append(values)
            for values in bad:
                with self.subTest(values=values):
                    self.assertEqual(client.post("/predict", json={"features": values}).status_code, 422)
            self.assertEqual(client.post("/predict", json={"features": FEATURES_A, "model": "arbitrary"}).status_code, 422)

    def test_monitoring_actual_inference_and_baseline(self):
        with self.client() as client:
            r = client.get("/monitoring")
            self.assertEqual(r.status_code, 200)
            d = r.json()
            self.assertEqual(d["parity"]["status"], "pass")
            self.assertEqual(d["sample_observations"], 2)
            self.assertEqual(d["models"]["trained"]["mae"], 2.0)
            self.assertAlmostEqual(d["models"]["trained"]["rmse"], 2.2360679775)
            self.assertEqual(d["models"]["trained"]["wape_pct"], 20.0)
            self.assertEqual(d["models"]["baseline"]["mae"], 2)
            self.assertEqual(d["monthly"][0]["period"], "2025-12")
            self.assertEqual(d["monthly"][0]["trained"]["mae"], 2)
            self.assertEqual(d["by_sku"][0]["sku_index"], 0)
            self.assertEqual(d["by_sku"][0]["trained"]["mae"], 1)
            self.assertEqual(d["drift_status"], "not_assessed")

    def test_training_reference_shift_diagnostics(self):
        self.write("model", dict(ARTIFACT, training_reference={
            "lag_1": {"mean": 4.0, "std": 2.0, "min": 0.0, "max": 5.0},
        }))
        with self.client() as client:
            result = client.get("/monitoring").json()
            diag = result["feature_shift_diagnostics"]
            self.assertEqual(diag["status"], "descriptive_historical_comparison")
            self.assertAlmostEqual(diag["features"]["lag_1"]["standardized_mean_difference"], 0.75)
            self.assertEqual(diag["features"]["lag_1"]["outside_training_range_pct"], 50.0)
            self.assertEqual(result["drift_status"], "not_assessed")

    def test_psi_recomputed_from_training_counts(self):
        import math
        p, q = [3.5 / 5, 1.5 / 5], [0.5 / 3, 2.5 / 3]
        psi = sum((b - a) * math.log(b / a) for a, b in zip(p, q))
        metrics = {"evaluation": {}, "provenance": PROVENANCE, "monitoring": {
            "psi_method": "Fixture",
            "feature_drift": [{"feature": "lag_1", "psi": psi, "reference_rows": 4,
                "test_rows": 2, "cutpoints": [5], "reference_counts": [3, 1],
                "test_counts": [0, 2]}],
        }}
        self.write("metrics", metrics)
        with self.client() as client:
            result = client.get("/monitoring")
            self.assertEqual(result.status_code, 200, result.text)
            d = result.json()["historical_psi"]
            self.assertEqual(d["status"], "verified_historical_shift_snapshot")
            self.assertAlmostEqual(d["features"][0]["psi"], psi)
            metrics["monitoring"]["feature_drift"][0]["test_counts"] = [1, 1]
            self.write("metrics", metrics)
            self.assertEqual(client.get("/monitoring").status_code, 503)

    def test_missing_data_and_mismatched_predictions(self):
        with self.client() as client:
            self.write("replay", dict(REPLAY, rows=[]))
            self.assertEqual(client.get("/monitoring").json()["sample_status"], "unavailable")
            replay = copy.deepcopy(REPLAY)
            replay["rows"][0]["prediction"] = 18.0
            self.write("replay", replay)
            self.assertEqual(client.get("/monitoring").status_code, 503)
            (self.path / "metrics.json").unlink()
            self.assertEqual(client.get("/metrics").status_code, 503)

    def test_malformed_model_fails_closed(self):
        m = copy.deepcopy(ARTIFACT); m["trees"][0]["children_left"][0] = 0
        self.write("model", m)
        with self.client() as client:
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/predict", json={"features": FEATURES_A}).status_code, 503)
        (self.path / "model.json").unlink()
        with self.client() as client:
            self.assertEqual(client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
