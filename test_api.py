"""Automated FastAPI TestClient verification suite for AquaSense AI.

Usage:
    python test_api.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import QUALITY_ORDER, app  # noqa: E402

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code}"
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["target"] == "CCME_WQI"
    assert data["feature_count"] == 12
    assert data["classes"] == QUALITY_ORDER
    assert "sklearn_version" in data and len(data["sklearn_version"]) > 0
    print(f"[PASS] GET /api/health (sklearn {data['sklearn_version']})")


def test_overview() -> None:
    resp = client.get("/api/overview")
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code}"
    data = resp.json()
    assert data["dataset"]["cleaned_records"] == 2818006
    assert len(data["dataset"]["class_distribution"]) == 5
    assert len(data["model_comparison"]) == 6
    assert data["area_validation"]["overlapping_areas"] == 0
    assert len(data["confusion_matrices"]["decision_tree"]["matrix"]) == 5
    assert len(data["confusion_matrices"]["logistic_regression"]["matrix"]) == 5
    assert len(data["roc_curves"]["decision_tree"]) == 5
    assert len(data["feature_importance"]["builtin"]) == 8
    assert len(data["feature_importance"]["permutation"]) == 8
    print("[PASS] GET /api/overview")


def test_frontend_static() -> None:
    resp = client.get("/")
    assert resp.status_code == 200, f"Frontend failed to load: {resp.status_code}"
    html = resp.text
    assert "AquaSense AI" in html
    assert "app.js" in html
    assert "style.css" in html
    print("[PASS] GET / (frontend index.html)")

    for asset in ["/style.css", "/app.js", "/assets/aquasense-hero.png"]:
        asset_resp = client.get(asset)
        assert asset_resp.status_code == 200, f"Asset missing: {asset}"
    print("[PASS] Static assets (style.css, app.js, assets/aquasense-hero.png)")


def test_predict_presets() -> None:
    samples = [
        (
            "Excellent Mountain River",
            "Excellent",
            {
                "Country": "Canada",
                "Waterbody Type": "River",
                "Ammonia (mg/l)": 0.0592,
                "Biochemical Oxygen Demand (mg/l)": 1.3,
                "Dissolved Oxygen (mg/l)": 8.15,
                "Orthophosphate (mg/l)": 0.0119,
                "pH (ph units)": 8.075,
                "Temperature (cel)": 9.885,
                "Nitrogen (mg/l)": 0.3439,
                "Nitrate (mg/l)": 11.7316,
                "Year": 1974,
                "Month": 1,
            },
        ),
        (
            "Fair Urban Lake",
            "Fair",
            {
                "Country": "Canada",
                "Waterbody Type": "Lake",
                "Ammonia (mg/l)": 2.0265,
                "Biochemical Oxygen Demand (mg/l)": 6.9557,
                "Dissolved Oxygen (mg/l)": 9.824,
                "Orthophosphate (mg/l)": 0.1635,
                "pH (ph units)": 7.79,
                "Temperature (cel)": 12.0,
                "Nitrogen (mg/l)": 2.6047,
                "Nitrate (mg/l)": 10.8732,
                "Year": 1991,
                "Month": 1,
            },
        ),
        (
            "Poor Industrial Effluent",
            "Poor",
            {
                "Country": "England",
                "Waterbody Type": "Effluent",
                "Ammonia (mg/l)": 52.4,
                "Biochemical Oxygen Demand (mg/l)": 14.1,
                "Dissolved Oxygen (mg/l)": 10.2,
                "Orthophosphate (mg/l)": 0.144,
                "pH (ph units)": 7.78,
                "Temperature (cel)": 12.9,
                "Nitrogen (mg/l)": 5.0,
                "Nitrate (mg/l)": 4.5,
                "Year": 2019,
                "Month": 1,
            },
        ),
    ]

    for name, expected, payload in samples:
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"Prediction failed for {name}: {resp.text}"
        result = resp.json()
        assert result["prediction"] == expected, (
            f"Preset '{name}' predicted {result['prediction']}, expected {expected}"
        )
        assert set(result["probabilities"].keys()) == set(QUALITY_ORDER)
        prob_sum = sum(result["probabilities"].values())
        assert 0.99 <= prob_sum <= 1.01, f"Probabilities do not sum to 1: {prob_sum}"
        assert "quality_meta" in result and "hex" in result["quality_meta"]
        print(
            f"[PASS] POST /api/predict ({name}) -> "
            f"{result['prediction']} ({result['confidence'] * 100:.1f}% confidence)"
        )


def test_predict_validation_error() -> None:
    bad_payload = {
        "Country": "Canada",
        "Waterbody Type": "River",
        "Ammonia (mg/l)": 0.1,
        "Biochemical Oxygen Demand (mg/l)": 1.5,
        "Dissolved Oxygen (mg/l)": 8.0,
        "Orthophosphate (mg/l)": 0.02,
        "pH (ph units)": 19.5,  # Invalid pH > 14
        "Temperature (cel)": 12.0,
        "Nitrogen (mg/l)": 0.4,
        "Nitrate (mg/l)": 1.0,
        "Year": 2020,
        "Month": 5,
    }
    resp = client.post("/api/predict", json=bad_payload)
    assert resp.status_code == 422, f"Expected 422 for invalid pH, got {resp.status_code}"
    print("[PASS] POST /api/predict rejects invalid pH (HTTP 422)")


if __name__ == "__main__":
    print("\nRunning AquaSense AI API test suite...\n")
    test_health()
    test_overview()
    test_frontend_static()
    test_predict_presets()
    test_predict_validation_error()
    print("\nAll tests passed successfully!\n")
