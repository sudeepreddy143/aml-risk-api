from fastapi.testclient import TestClient

from app.main import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_legit_like():
    with TestClient(app) as client:
        r = client.post(
            "/predict",
            json={
                "amount": 15.0,
                "hour": 12,
                "distance_from_home": 2.0,
                "repeat_retailer": 1,
                "used_chip": 1,
                "online_order": 0,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert "fraud_probability" in body
    assert "is_fraud" in body
    assert "threshold" in body
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_high_risk():
    with TestClient(app) as client:
        r = client.post(
            "/predict",
            json={
                "amount": 2000.0,
                "hour": 2,
                "distance_from_home": 150.0,
                "repeat_retailer": 0,
                "used_chip": 0,
                "online_order": 1,
            },
        )
    assert r.status_code == 200
    assert r.json()["fraud_probability"] > 0.3
