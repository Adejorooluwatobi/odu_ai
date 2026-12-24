"""Swappable AI model contracts for Aríran, Amòye, and Ohùn.

Every model is isolated behind a Protocol so commercial-licensing swaps
(e.g., AGPL YOLO -> Apache RT-DETR, CC-BY-NC MMS-TTS -> self-trained TTS)
require only a new adapter class, never an application rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

ShellState = Literal["open", "closed", "uncertain"]


@dataclass(frozen=True, slots=True)
class DetectedBox:
    x_center: float
    y_center: float
    width: float
    height: float
    state: ShellState
    confidence: float


@dataclass(frozen=True, slots=True)
class ShellDetectionResult:
    boxes: list[DetectedBox]
    model_name: str
    license: str
    latency_ms: int


@dataclass(frozen=True, slots=True)
class LLMRequest:
    system_prompt: str
    user_prompt: str
    language: str = "yo"
    temperature: float = 0.2
    max_tokens: int = 512


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model_name: str
    provider: str
    license: str
    latency_ms: int


class ShellDetector(Protocol):
    def detect(self, image_bytes: bytes) -> ShellDetectionResult: ...


class LLMProvider(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...
