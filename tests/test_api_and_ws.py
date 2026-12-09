"""Integration tests for FastAPI REST endpoints, dashboard HTML, and WebSocket /ws/stream."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "streamguard-mlops"
    assert body["cost_matrix"]["false_negative_cost_usd"] == 180.0
    assert body["cost_matrix"]["false_positive_cost_usd"] == 12.0


def test_dashboard_root_serves_html(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "streamguard-mlops" in resp.text
    assert "Inject Drift" in resp.text


def test_model_metrics_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/model/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["pr_auc"] >= 0.55
    assert body["roc_auc"] >= 0.90
    assert body["default_threshold_metrics"]["threshold"] == 0.50
    assert body["optimal_threshold_metrics"]["expected_cost_usd"] <= body["default_threshold_metrics"]["expected_cost_usd"]


def test_predict_endpoint_scores_single_transaction(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/predict",
        json={
            "amount": 2900.0,
            "velocity_1h": 9,
            "distance_km": 3500.0,
            "device_trust_score": 0.05,
            "merchant_risk": 0.95,
            "hour_of_day": 3,
            "is_international": 1,
            "account_age_days": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"]["decision"] == "BLOCK"
    assert body["prediction"]["fraud_probability"] > 0.7
    assert len(body["prediction"]["top_risk_factors"]) == 3


def test_simulate_stream_drift_and_alerts_endpoints(api_client: TestClient) -> None:
    # 1. Inject drifted batch
    sim_resp = api_client.post(
        "/api/stream/simulate",
        json={"count": 90, "inject_drift": True, "reset_drift_window": True},
    )
    assert sim_resp.status_code == 200
    sim_body = sim_resp.json()
    assert sim_body["ingested"] == 90
    assert sim_body["drift"]["overall_status"] == "DRIFT_ALERT"

    # 2. Verify /api/drift reports DRIFT_ALERT
    drift_resp = api_client.get("/api/drift")
    assert drift_resp.status_code == 200
    assert drift_resp.json()["overall_status"] == "DRIFT_ALERT"
    assert drift_resp.json()["max_psi"] >= 0.20

    # 3. Verify /api/alerts returns flagged/blocked transactions
    alerts_resp = api_client.get("/api/alerts")
    assert alerts_resp.status_code == 200
    assert alerts_resp.json()["counts"]["total_scored"] == 90
    assert len(alerts_resp.json()["alerts"]) >= 1


def test_websocket_stream_snapshot_simulate_and_ping(api_client: TestClient) -> None:
    with api_client.websocket_connect("/ws/stream") as ws:
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot"
        assert "metrics" in snapshot
        assert "drift" in snapshot

        ws.send_json({"action": "simulate", "count": 4, "inject_drift": False})
        tx_frames = [ws.receive_json() for _ in range(4)]
        assert all(frame["type"] == "transaction" for frame in tx_frames)
        assert all(frame["prediction"]["decision"] in {"APPROVE", "REVIEW", "BLOCK"} for frame in tx_frames)

        drift_update = ws.receive_json()
        assert drift_update["type"] == "drift_update"
        assert drift_update["drift"]["samples_observed"] == 4

        ws.send_json({"action": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_websocket_stream_reset_drift(api_client: TestClient) -> None:
    api_client.post("/api/stream/simulate", json={"count": 60, "inject_drift": True})
    with api_client.websocket_connect("/ws/stream") as ws:
        snap = ws.receive_json()
        assert snap["drift"]["samples_observed"] == 60

        ws.send_json({"action": "reset_drift"})
        cleared = ws.receive_json()
        assert cleared["type"] == "drift_update"
        assert cleared["drift"]["samples_observed"] == 0
        assert cleared["drift"]["overall_status"] == "HEALTHY"
