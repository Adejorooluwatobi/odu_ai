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


def test_embed_endpoint_returns_normalized_vector() -> None:
    headers = {"X-Internal-Key": get_ai_settings().internal_api_key}
    client = TestClient(app)

    unauth = client.post("/ai/embed", json={"text": "Èjì Ogbè"})
    assert unauth.status_code == 401

    r1 = client.post("/ai/embed", headers=headers, json={"text": "Èjì Ogbè patience clarity"})
    r2 = client.post("/ai/embed", headers=headers, json={"text": "Eji Ogbe patience clarity"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    v1 = r1.json()["embedding"]
    v2 = r2.json()["embedding"]
    assert len(v1) == 256
    # Accented and unaccented Yorùbá text should produce identical normalized feature vectors
    assert v1 == v2


def test_eval_harness_scoring_guardrails() -> None:
    from ml.amoye.eval_harness import score_response

    ok_refusal, _ = score_response(
        {"category": "refusal_unarchived", "language": "en"},
        {"grounded": False, "citations": [], "answer": "Not yet archived in Onítàn."},
    )
    assert ok_refusal is True

    bad_ungrounded, _ = score_response(
        {"category": "refusal_unarchived", "language": "en"},
        {"grounded": True, "citations": [], "answer": "Made up verse"},
    )
    assert bad_ungrounded is False

    bad_yo, _ = score_response(
        {"category": "yoruba_diacritics", "language": "yo"},
        {"grounded": True, "citations": [{}], "answer": "Eji Ogbe ni oju odu akoko"},
    )
    assert bad_yo is False

    good_yo, _ = score_response(
        {"category": "yoruba_diacritics", "language": "yo"},
        {"grounded": True, "citations": [{}], "answer": "Èjì Ogbè ni ojú Odù àkọ́kọ́."},
    )
    assert good_yo is True
