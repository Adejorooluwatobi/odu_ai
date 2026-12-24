"""Default stub providers + OpenAI-compatible hosted LLM adapter (e.g., Qwen3)."""

from __future__ import annotations

import time

import httpx

from app.core.config import AiSettings
from app.interfaces.contracts import (
    DetectedBox,
    LLMRequest,
    LLMResponse,
    ShellDetectionResult,
)


class StubShellDetector:
    """Placeholder until Aríran v1 weights are trained on Kaggle in Phase 1/2."""

    def __init__(self, settings: AiSettings) -> None:
        self._settings = settings

    def detect(self, image_bytes: bytes) -> ShellDetectionResult:
        _ = image_bytes
        # Returns an explicit empty detection so callers never mistake stub output for a real cast
        return ShellDetectionResult(
            boxes=[],
            model_name=self._settings.ariran_model_name,
            license=self._settings.ariran_license,
            latency_ms=1,
        )


class StubLLMProvider:
    """Safe offline/CI stub echoing grounded context without inventing verses."""

    def __init__(self, settings: AiSettings) -> None:
        self._settings = settings

    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text=(
                f"[Amòye stub | lang={request.language}] "
                "Grounded explanation ready once hosted LLM credentials are configured."
            ),
            model_name=self._settings.llm_model_name,
            provider="stub",
            license=self._settings.llm_license,
            latency_ms=1,
        )


class OpenAICompatibleLLMProvider:
    """Calls any OpenAI-compatible open-weight inference API (Qwen3, Together, Fireworks, vLLM)."""

    def __init__(self, settings: AiSettings) -> None:
        self._settings = settings

    def generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        url = f"{self._settings.llm_api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._settings.llm_model_name,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        text = data["choices"][0]["message"]["content"]
        return LLMResponse(
            text=text,
            model_name=self._settings.llm_model_name,
            provider="openai_compatible",
            license=self._settings.llm_license,
            latency_ms=elapsed_ms,
        )


def make_demo_boxes() -> list[DetectedBox]:
    """Helper for unit tests and local mock demos."""
    return [
        DetectedBox(0.25, 0.2 * i, 0.1, 0.1, "open", 0.98) for i in range(1, 5)
    ] + [
        DetectedBox(0.75, 0.2 * i, 0.1, 0.1, "open", 0.98) for i in range(1, 5)
    ]
