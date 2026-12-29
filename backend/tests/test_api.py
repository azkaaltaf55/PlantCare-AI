"""
PlantCare AI — Automated Backend, NLP, Database & ML Tests
==========================================================
Run with:
    pytest -v backend/tests/test_api.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app, disease_db
from ml.predict import PlantDiseaseClassifier

client = TestClient(app)


def test_disease_database_has_all_38_classes() -> None:
    records = disease_db.all()
    assert len(records) == 38, f"Expected 38 PlantVillage classes, got {len(records)}"

    # Ensure unique IDs and non-empty fields
    ids = [r["id"] for r in records]
    assert len(set(ids)) == 38
    for rec in records:
        assert rec["label"]
        assert rec["display_name"]
        assert rec["crop"]
        assert rec["symptoms"]
        assert rec["organic_treatment"]
        assert rec["prevention"]


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"]["total_classes"] == 38
    assert data["nlp_engine"]["corpus_documents"] == 38


def test_disease_library_endpoints() -> None:
    resp = client.get("/api/diseases")
    assert resp.status_code == 200
    assert len(resp.json()) == 38

    filtered = client.get("/api/diseases", params={"crop": "Tomato", "category": "Viral"})
    assert filtered.status_code == 200
    viral_tomato = filtered.json()
    assert len(viral_tomato) == 2

    detail = client.get("/api/diseases/tomato-early-blight")
    assert detail.status_code == 200
    assert detail.json()["label"] == "Tomato with Early Blight"

    missing = client.get("/api/diseases/does-not-exist")
    assert missing.status_code == 404


def test_nlp_symptom_analysis_tomato_early_blight() -> None:
    resp = client.post(
        "/api/analyze/symptoms",
        json={
            "symptoms": "My tomato lower leaves have brown spots with concentric bullseye rings and yellow halos",
            "crop": "Tomato",
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["analysis_type"] == "nlp_symptom_match"
    assert "NOT an ML image diagnosis" in data["notice"]
    assert data["detected_crop"] == "Tomato"
    assert len(data["matches"]) == 5
    top_label = data["matches"][0]["disease"]["label"]
    assert top_label == "Tomato with Early Blight", f"Unexpected top NLP match: {top_label}"
    assert data["matches"][0]["similarity_score"] > 0.2


def test_nlp_symptom_analysis_powdery_mildew() -> None:
    resp = client.post(
        "/api/analyze/symptoms",
        json={
            "symptoms": "white powdery dust coating on squash leaves that are curling and drying out",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    top_label = resp.json()["matches"][0]["disease"]["label"]
    assert top_label == "Squash with Powdery Mildew", f"Unexpected top NLP match: {top_label}"


def test_nlp_symptom_analysis_validation() -> None:
    resp = client.post("/api/analyze/symptoms", json={"symptoms": "ab"})
    assert resp.status_code == 422


def test_image_prediction_rejects_invalid_file() -> None:
    resp = client.post(
        "/api/predict/image",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400

    resp_corrupt = client.post(
        "/api/predict/image",
        files={"file": ("broken.jpg", b"not-real-jpeg-bytes", "image/jpeg")},
    )
    assert resp_corrupt.status_code == 400


def test_real_ml_inference_and_label_alignment() -> None:
    """Downloads/loads the real MobileNetV2 model and verifies 38/38 label alignment."""
    clf = PlantDiseaseClassifier()
    clf.load()

    # Check every single model label maps cleanly to data/diseases.json
    with Path("data/diseases.json").open("r", encoding="utf-8") as fh:
        db_labels = {row["label"] for row in json.load(fh)}
    model_labels = set(clf._id2label.values())
    assert model_labels == db_labels, (
        f"Mismatch! Missing in DB: {model_labels - db_labels}; Extra in DB: {db_labels - model_labels}"
    )

    # Create a real green RGB synthetic leaf-color test image (just to exercise full tensor pipeline)
    img = Image.new("RGB", (256, 256), color=(42, 128, 52))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    resp = client.post(
        "/api/predict/image",
        files={"file": ("green_sample.jpg", buf.getvalue(), "image/jpeg")},
        params={"top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["analysis_type"] == "ml_image_classification"
    assert len(data["top_k_predictions"]) == 5
    probs = [p["confidence"] for p in data["top_k_predictions"]]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) <= 1.0001
    assert data["disease_details"] is not None
    assert data["inference_time_ms"] > 0
