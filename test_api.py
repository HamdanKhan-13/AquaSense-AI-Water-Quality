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


def test_predict_live_tag_and_diagnostics() -> None:
    resp = client.post(
        "/api/predict",
        json={
            "Country": "USA [LIVE API]",
            "Waterbody Type": "River",
            "Ammonia (mg/l)": 0.05,
            "Biochemical Oxygen Demand (mg/l)": 1.8,
            "Dissolved Oxygen (mg/l)": 9.4,
            "Orthophosphate (mg/l)": 0.028,
            "pH (ph units)": 7.8,
            "Temperature (cel)": 14.2,
            "Nitrogen (mg/l)": 1.15,
            "Nitrate (mg/l)": 1.85,
            "Year": 2026,
            "Month": 12,
        },
    )
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code} {resp.text}"
    data = resp.json()
    assert data["input_summary"]["Country"] == "USA"
    assert "diagnostics" in data and len(data["diagnostics"]) == 8
    top_names = [d["label"] for d in data["diagnostics"][:4]]
    assert top_names == ["Orthophosphate", "Ammonia", "BOD", "Dissolved Oxygen"]
    assert all(d["status"] in ("optimal", "elevated", "critical") for d in data["diagnostics"])
    print(f"[PASS] POST /api/predict ([LIVE API] tag + diagnostics + Year 2026) -> {data['prediction']}")


def test_stations_registry() -> None:
    resp = client.get("/api/stations")
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code}"
    data = resp.json()
    live_countries = [c["country"] for c in data["live_api_countries"]]
    expected_live = [
        "USA", "England", "France", "Canada", "Australia",
        "Netherlands", "Germany", "Ireland", "Spain", "Italy",
    ]
    assert live_countries == expected_live, f"Live API mismatch: {live_countries}"
    assert all("[LIVE API]" in c["display"] for c in data["live_api_countries"])

    pk = next((c for c in data["verified_countries"] if c["country"] == "Pakistan"), None)
    assert pk is not None and len(pk["stations"]) == 5
    pk_names = [s["name"] for s in pk["stations"]]
    for expected in [
        "Rawal Lake Islamabad",
        "Simly Dam Islamabad",
        "Soan River Upstream Rawalpindi",
        "Soan River / Leh Nullah Confluence",
        "Indus River Tarbela",
    ]:
        assert expected in pk_names, f"Missing Pakistan station: {expected}"
    assert len(data["verified_countries"]) >= 15
    assert len(data["world_countries"]) >= 50
    print(
        f"[PASS] GET /api/stations ({len(live_countries)} live APIs, "
        f"{len(data['verified_countries'])} verified incl. 5 Pakistan sites, "
        f"{len(data['world_countries'])} world countries)"
    )


def test_fetch_station() -> None:
    # 1. Pakistan verified station
    r_pk = client.get("/api/fetch-station", params={"country": "Pakistan", "station_id": "PK-RAWAL"})
    assert r_pk.status_code == 200
    d_pk = r_pk.json()
    assert d_pk["mode"] == "VERIFIED_FALLBACK"
    assert d_pk["station_name"] == "Rawal Lake Islamabad"
    assert "Orthophosphate (mg/l)" in d_pk["parameters"]
    print(f"[PASS] GET /api/fetch-station (Pakistan / Rawal Lake) -> mode={d_pk['mode']}")

    # 2. Live API country (graceful fallback if external gov API times out >4s)
    r_live = client.get("/api/fetch-station", params={"country": "USA [LIVE API]", "station_id": "01646500"})
    assert r_live.status_code == 200
    d_live = r_live.json()
    assert d_live["mode"] in ("LIVE_API", "VERIFIED_FALLBACK")
    assert d_live["country"] == "USA"
    print(f"[PASS] GET /api/fetch-station (USA [LIVE API]) -> mode={d_live['mode']}, live={len(d_live['live_parameters'])}")

    # 3. Other world country baseline
    r_other = client.get("/api/fetch-station", params={"country": "Norway"})
    assert r_other.status_code == 200
    assert r_other.json()["mode"] == "VERIFIED_FALLBACK"
    print("[PASS] GET /api/fetch-station (World country Norway) -> baseline loaded")


def test_batch_csv() -> None:
    t_resp = client.get("/api/batch-template")
    assert t_resp.status_code == 200
    csv_text = t_resp.text
    assert "CCME_WQI" in csv_text

    # Test JSON csv_text mode
    b_resp = client.post("/api/predict-batch", json={"csv_text": csv_text})
    assert b_resp.status_code == 200, f"Batch failed: {b_resp.text}"
    data = b_resp.json()
    assert data["total_rows"] == 50
    assert data["processed"] == 50
    assert data["failed"] == 0
    assert data["accuracy_pct"] is not None
    assert "prediction" in data["output_csv"]

        # Test raw text/csv mode
    raw_resp = client.post("/api/predict-batch", content=csv_text, headers={"Content-Type": "text/csv"})
    assert raw_resp.status_code == 200
    assert raw_resp.json()["processed"] == 50
    print(
        f"[PASS] GET /api/batch-template & POST /api/predict-batch -> "
        f"{data['processed']}/50 processed, accuracy={data['accuracy_pct']}%"
    )


if __name__ == "__main__":
    print("\nRunning AquaSense AI API test suite...\n")
    test_health()
    test_overview()
    test_frontend_static()
    test_predict_presets()
    test_predict_validation_error()
    test_predict_live_tag_and_diagnostics()
    test_stations_registry()
    test_fetch_station()
    test_batch_csv()
    print("\nAll tests passed successfully!\n")
