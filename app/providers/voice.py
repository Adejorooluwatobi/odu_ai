"""Swappable Speech-to-Text (STT) and Text-to-Speech (TTS) providers for Ohùn.

Non-commercial models (e.g., `facebook/mms-tts-yor`, CC-BY-NC-4.0) are isolated
behind Protocols with explicit license metadata so they can be replaced cleanly
before any commercial launch.
"""

from __future__ import annotations

import io
import math
import struct
import time
import wave
from dataclasses import dataclass
from typing import Protocol

from app.core.config import AiSettings


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    text: str
    detected_language: str
    model_name: str
    license: str
    latency_ms: int


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    audio_bytes: bytes
    content_type: str
    language: str
    model_name: str
    license: str
    latency_ms: int


class SpeechToTextProvider(Protocol):
    def transcribe(
        self, audio_bytes: bytes, language_hint: str | None = None
    ) -> TranscriptionResult: ...


class TextToSpeechProvider(Protocol):
    def synthesize(self, text: str, language: str = "yo") -> SynthesisResult: ...


def _build_demo_wav(duration_seconds: float = 0.35, frequency_hz: float = 440.0) -> bytes:
    """Generate a tiny, standards-compliant 16kHz mono PCM WAV clip for stub/CI playback."""
    sample_rate = 16000
    n_samples = int(sample_rate * duration_seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            # Gentle fade-in/out soft tone so audio players validate cleanly
            envelope = math.sin(math.pi * i / max(1, n_samples - 1))
            val = int(2000 * envelope * math.sin(2 * math.pi * frequency_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class StubSpeechToTextProvider:
    """Zero-dependency STT stub for CI and local testing without GPU/model downloads."""

    def __init__(self, settings: AiSettings) -> None:
        self._settings = settings

    def transcribe(
        self, audio_bytes: bytes, language_hint: str | None = None
    ) -> TranscriptionResult:
        started = time.perf_counter()
        lang = language_hint if language_hint in {"yo", "en", "fr"} else "en"
        sample_by_lang = {
            "yo": "Kí ni ìtumọ̀ Èjì Ogbè?",
            "en": "What does Èjì Ogbè teach?",
            "fr": "Que signifie Èjì Ogbè ?",
        }
        _ = len(audio_bytes)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return TranscriptionResult(
            text=sample_by_lang[lang],
            detected_language=lang,
            model_name=self._settings.ohun_stt_model,
            license="MIT",
            latency_ms=elapsed_ms,
        )


class StubTextToSpeechProvider:
    """Zero-dependency TTS stub returning valid WAV audio bytes for CI and local dev."""

    def __init__(self, settings: AiSettings) -> None:
        self._settings = settings

    def synthesize(self, text: str, language: str = "yo") -> SynthesisResult:
        started = time.perf_counter()
        _ = text
        lang = language if language in {"yo", "en", "fr"} else "yo"
        freq = {"yo": 440.0, "en": 523.25, "fr": 493.88}[lang]
        wav = _build_demo_wav(duration_seconds=0.35, frequency_hz=freq)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return SynthesisResult(
            audio_bytes=wav,
            content_type="audio/wav",
            language=lang,
            model_name=self._settings.ohun_tts_model,
            license=self._settings.ohun_tts_license,
            latency_ms=elapsed_ms,
        )
