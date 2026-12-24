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


def test_ohun_transcribe_and_speak_endpoints() -> None:
    import base64

    headers = {"X-Internal-Key": get_ai_settings().internal_api_key}
    client = TestClient(app)

    # Auth enforced
    assert client.post("/ai/speak", json={"text": "Èjì Ogbè", "language": "yo"}).status_code == 401

    # Transcribe
    tr = client.post(
        "/ai/transcribe",
        headers=headers,
        files={"file": ("voice.webm", b"fake-audio", "audio/webm")},
        data={"language_hint": "yo"},
    )
    assert tr.status_code == 200
    assert tr.json()["detected_language"] == "yo"
    assert "Èjì Ogbè" in tr.json()["text"]

    # Speak returns valid RIFF/WAVE bytes
    sp = client.post(
        "/ai/speak",
        headers=headers,
        json={"text": "Èjì Ogbè ni ojú Odù àkọ́kọ́.", "language": "yo"},
    )
    assert sp.status_code == 200
    body = sp.json()
    assert body["content_type"] == "audio/wav"
    raw = base64.b64decode(body["audio_base64"])
    assert raw.startswith(b"RIFF")


def test_ariran_whole_cast_evaluator_and_leakage_guard() -> None:
    import pytest

    from ml.ariran.eval_whole_cast import (
        CastEvalRecord,
        assert_no_split_leakage,
        evaluate_whole_casts,
    )

    # Leakage caught when same (chain, session) appears in both train and test
    with pytest.raises(ValueError, match="Data leakage"):
        assert_no_split_leakage(
            ["chain01_sess01_mat_daylight_001.jpg"],
            ["chain01_sess01_mat_daylight_002.jpg"],
        )

    # Clean split passes
    assert_no_split_leakage(
        ["chain01_sess01_mat_daylight_001.jpg"],
        ["chain02_sess02_wood_warm_001.jpg"],
    )

    # Whole-cast gate check
    metrics = evaluate_whole_casts(
        [
            CastEvalRecord("chain02_sess02_a_b_01.jpg", "11111111", "11111111"),
            CastEvalRecord("chain02_sess02_a_b_02.jpg", "00000000", "00000000"),
            CastEvalRecord("chain02_sess02_a_b_03.jpg", "11110000", "11110001"),  # 1 shell wrong
        ],
        gate=0.95,
    )
    assert metrics.exact_whole_casts == 2
    assert metrics.whole_cast_accuracy == round(2 / 3, 4)
    assert metrics.passed_gate is False
