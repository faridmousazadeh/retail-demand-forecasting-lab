"""Verify real published model artifact and replay parity via the actual API."""
import math
from fastapi.testclient import TestClient
from retail_api import app, find_data_dir, ReplayData

with TestClient(app) as client:
    health = client.get("/health")
    assert health.status_code == 200, health.text
    assert health.json()["trained_model_served"] is True
    metrics = client.get("/metrics")
    assert metrics.status_code == 200, metrics.text
    replay = ReplayData.model_validate_json((find_data_dir() / "replay.json").read_bytes())
    assert replay.rows, "A verified trained-model demo needs real parity records."
    for row in replay.rows:
        response = client.post("/predict", json={"features": row.features})
        assert response.status_code == 200, response.text
        prediction = response.json()["prediction"]
        assert abs(prediction - row.prediction) <= 1e-8 + 1e-9 * abs(row.prediction), (row.date, row.sku_index)
    monitor = client.get("/monitoring")
    assert monitor.status_code == 200, monitor.text
    result = monitor.json()
    assert result["parity"]["status"] == "pass"
    assert result["parity"]["checked"] == len(replay.rows)
    assert result["live_feed"] is False
    assert result["drift_status"] == "not_assessed"
    assert sum(item["trained"]["paired_observations"] for item in result["monthly"]) == len(replay.rows)
    assert sum(item["trained"]["paired_observations"] for item in result["by_sku"]) == len(replay.rows)
    published_metrics = metrics.json()
    if published_metrics.get("monitoring", {}).get("feature_drift"):
        assert result["historical_psi"]["status"] == "verified_historical_shift_snapshot"
        assert len(result["historical_psi"]["features"]) == len(published_metrics["monitoring"]["feature_drift"])
        print(f"Verified retrospective PSI bin counts and values for {len(result['historical_psi']['features'])} features.")
    evaluation = published_metrics["evaluation"]
    for name, key in (("trained", "model"), ("baseline", "baseline")):
        for metric in ("mae", "rmse", "wape_pct"):
            assert math.isclose(result["models"][name][metric], evaluation[key][metric], rel_tol=1e-9, abs_tol=1e-8)
    print(f"Verified real exported artifact: {len(replay.rows)} inference parity records.")
    print(f"Historical sample MAE: {result['models']['trained']['mae']:.6f}; RMSE: {result['models']['trained']['rmse']:.6f}")
