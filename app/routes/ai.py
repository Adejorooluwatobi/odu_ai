"""Stateless internal AI endpoints (`/ai/*`) called exclusively by `odu-backend`."""

from __future__ import annotations

import base64
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import BaseModel, Field

from app.core.auth import require_internal_key
from app.core.config import get_ai_settings
from app.interfaces.contracts import LLMRequest
from app.providers.embeddings import DeterministicHashEmbeddingProvider
from app.providers.stubs import (
    OpenAICompatibleLLMProvider,
    StubLLMProvider,
)
from app.providers.vision import build_shell_detector
from app.providers.voice import StubSpeechToTextProvider, StubTextToSpeechProvider

router = APIRouter(prefix="/ai", tags=["Internal AI Engine"])

AMOYE_SYSTEM_PROMPT = (
    "You are Amòye (The Wise One), a respectful Yorùbá cultural preservation and teaching "
    "assistant inside Odù AI. You are NEVER a replacement for a Babaláwo. "
    "Explain ONLY using the verified Onítàn context provided. "
    "NEVER invent or guess an Ẹsẹ Ifá verse. Preserve accurate Yorùbá tone marks."
)


class VerifiedContextItem(BaseModel):
    citation: str
    text: str


class ExplainRequest(BaseModel):
    odu_name: str
    signature: str = Field(..., min_length=8, max_length=8)
    verified_context: list[VerifiedContextItem] = Field(default_factory=list)
    question: str = Field(..., min_length=1)
    language: Literal["yo", "en", "fr"] = "yo"


class ExplainResponse(BaseModel):
    grounded: bool
    explanation: str
    model_name: str
    provider: str
    license: str
    latency_ms: int


class DetectedBoxOut(BaseModel):
    x_center: float
    y_center: float
    width: float
    height: float
    state: Literal["open", "closed", "uncertain"]
    confidence: float


class DetectShellsResponse(BaseModel):
    boxes: list[DetectedBoxOut]
    model_name: str
    license: str
    latency_ms: int


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1)


class EmbedResponse(BaseModel):
    embedding: list[float]
    dimensions: int
    model_name: str
    license: str
    latency_ms: int


class TranscribeResponse(BaseModel):
    text: str
    detected_language: str
    model_name: str
    license: str
    latency_ms: int


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    language: Literal["yo", "en", "fr"] = "yo"


class SpeakResponse(BaseModel):
    audio_base64: str
    content_type: str
    language: str
    model_name: str
    license: str
    latency_ms: int


@router.get("/health")
def ai_health() -> dict[str, object]:
    settings = get_ai_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "models": {
            "amoye": {"model": settings.llm_model_name, "license": settings.llm_license},
            "ariran": {"model": settings.ariran_model_name, "license": settings.ariran_license},
            "ohun_stt": {"model": settings.ohun_stt_model},
            "ohun_tts": {"model": settings.ohun_tts_model, "license": settings.ohun_tts_license},
        },
    }


@router.post(
    "/embed",
    response_model=EmbedResponse,
    dependencies=[Depends(require_internal_key)],
)
def embed_text(payload: EmbedRequest) -> EmbedResponse:
    provider = DeterministicHashEmbeddingProvider()
    res = provider.embed(payload.text)
    return EmbedResponse(
        embedding=res.embedding,
        dimensions=res.dimensions,
        model_name=res.model_name,
        license=res.license,
        latency_ms=res.latency_ms,
    )


@router.post(
    "/transcribe",
    response_model=TranscribeResponse,
    dependencies=[Depends(require_internal_key)],
)
async def transcribe_audio(
    file: UploadFile = File(...),  # noqa: B008
    language_hint: str | None = Form(default=None),  # noqa: B008
) -> TranscribeResponse:
    settings = get_ai_settings()
    audio_bytes = await file.read()
    provider = StubSpeechToTextProvider(settings)
    res = provider.transcribe(audio_bytes, language_hint=language_hint)
    return TranscribeResponse(
        text=res.text,
        detected_language=res.detected_language,
        model_name=res.model_name,
        license=res.license,
        latency_ms=res.latency_ms,
    )


@router.post(
    "/speak",
    response_model=SpeakResponse,
    dependencies=[Depends(require_internal_key)],
)
def speak_text(payload: SpeakRequest) -> SpeakResponse:
    settings = get_ai_settings()
    provider = StubTextToSpeechProvider(settings)
    res = provider.synthesize(payload.text, language=payload.language)
    return SpeakResponse(
        audio_base64=base64.b64encode(res.audio_bytes).decode("ascii"),
        content_type=res.content_type,
        language=res.language,
        model_name=res.model_name,
        license=res.license,
        latency_ms=res.latency_ms,
    )


@router.post(
    "/detect-shells",
    response_model=DetectShellsResponse,
    dependencies=[Depends(require_internal_key)],
)
async def detect_shells(file: UploadFile = File(...)) -> DetectShellsResponse:  # noqa: B008
    settings = get_ai_settings()
    image_bytes = await file.read()
    detector = build_shell_detector(settings)
    result = detector.detect(image_bytes)
    return DetectShellsResponse(
        boxes=[
            DetectedBoxOut(
                x_center=b.x_center,
                y_center=b.y_center,
                width=b.width,
                height=b.height,
                state=b.state,
                confidence=b.confidence,
            )
            for b in result.boxes
        ],
        model_name=result.model_name,
        license=result.license,
        latency_ms=result.latency_ms,
    )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    dependencies=[Depends(require_internal_key)],
)
def explain_odu(payload: ExplainRequest) -> ExplainResponse:
    settings = get_ai_settings()

    # Strict cultural guardrail: refuse gracefully if Onítàn provided zero verified sources
    if not payload.verified_context:
        refusal_by_lang = {
            "en": (
                f"Verified cultural verses for {payload.odu_name} ({payload.signature}) "
                "are not yet archived in Onítàn. Odù AI never invents Ẹsẹ Ifá."
            ),
            "yo": (
                f"Àwọn ẹsẹ Ifá tí a fìdí rẹ̀ múlẹ̀ fún {payload.odu_name} ({payload.signature}) "
                "kò tíì wà nínú Onítàn. Odù AI kì í dá ẹsẹ Ifá sílẹ̀."
            ),
            "fr": (
                f"Les versets vérifiés pour {payload.odu_name} ({payload.signature}) "
                "ne sont pas encore archivés dans Onítàn. Odù AI n'invente jamais d'Ẹsẹ Ifá."
            ),
        }
        return ExplainResponse(
            grounded=False,
            explanation=refusal_by_lang[payload.language],
            model_name="guardrail-refusal",
            provider="deterministic",
            license="internal",
            latency_ms=0,
        )

    context_block = "\n\n".join(
        f"[{item.citation}] {item.text}" for item in payload.verified_context
    )
    provider = (
        OpenAICompatibleLLMProvider(settings)
        if settings.llm_provider == "openai_compatible" and settings.llm_api_base
        else StubLLMProvider(settings)
    )
    resp = provider.generate(
        LLMRequest(
            system_prompt=AMOYE_SYSTEM_PROMPT,
            user_prompt=(
                f"Odù: {payload.odu_name} ({payload.signature})\n"
                f"Response language: {payload.language}\n"
                f"Question: {payload.question}\n\n"
                f"Verified Context:\n{context_block}"
            ),
            language=payload.language,
        )
    )
    return ExplainResponse(
        grounded=True,
        explanation=resp.text,
        model_name=resp.model_name,
        provider=resp.provider,
        license=resp.license,
        latency_ms=resp.latency_ms,
    )
