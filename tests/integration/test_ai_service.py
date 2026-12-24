"""Integration tests for the standalone `odu-ai` microservice."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import get_ai_settings
from app.main import app


def test_ai_health_reports_model_licenses() -> None:
    client = TestClient(app)
    resp = client.get("/ai/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "amoye" in body["models"]
    assert "ariran" in body["models"]
    assert "ohun_tts" in body["models"]


def test_internal_key_required_for_compute_endpoints() -> None:
    client = TestClient(app)
    resp = client.post(
        "/ai/explain",
        json={
            "odu_name": "Èjì Ogbè",
            "signature": "11111111",
            "verified_context": [],
            "question": "What does Èjì Ogbè teach?",
            "language": "en",
        },
    )
    assert resp.status_code == 401


def test_explain_refuses_when_no_verified_context_provided() -> None:
    headers = {"X-Internal-Key": get_ai_settings().internal_api_key}
    client = TestClient(app)
    resp = client.post(
        "/ai/explain",
        headers=headers,
        json={
            "odu_name": "Òtúúrúpọ̀n Ìká",
            "signature": "00100100",
            "verified_context": [],
            "question": "Recite a verse.",
            "language": "en",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is False
    assert "not yet archived" in data["explanation"]


def test_explain_grounded_with_verified_context() -> None:
    headers = {"X-Internal-Key": get_ai_settings().internal_api_key}
    client = TestClient(app)
    resp = client.post(
        "/ai/explain",
        headers=headers,
        json={
            "odu_name": "Èjì Ogbè",
            "signature": "11111111",
            "verified_context": [
                {"citation": "Council Verified #1", "text": "Authentic sample verse."}
            ],
            "question": "Explain this verse.",
            "language": "yo",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["grounded"] is True


def test_detect_shells_endpoint() -> None:
    headers = {"X-Internal-Key": get_ai_settings().internal_api_key}
    client = TestClient(app)
    resp = client.post(
        "/ai/detect-shells",
        headers=headers,
        files={"file": ("cast.jpg", b"fake-jpeg-bytes", "image/jpeg")},
    )
    assert resp.status_code == 200
    assert "boxes" in resp.json()
