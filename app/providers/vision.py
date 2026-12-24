"""Swappable Computer Vision providers for Aríran (The Seer).

Supports:
  - `stub`: zero-dependency default for CI/dev (or `ARIRAN_DEMO_MODE=true` for 8 demo boxes)
  - `yolo`: real Ultralytics YOLO11/YOLOv8 detector (`AGPL-3.0`, non-profit phase;
            swap to Apache-2.0 RT-DETR adapter before any commercial release)
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Literal

from app.core.config import AiSettings
from app.interfaces.contracts import DetectedBox, ShellDetectionResult
from app.providers.stubs import make_demo_boxes

ShellLabel = Literal["open", "closed", "uncertain"]
CLASS_ID_TO_STATE: dict[int, ShellLabel] = {
    0: "open",
    1: "closed",
    2: "uncertain",
}


class YoloShellDetector:
    """Lazy-loading Ultralytics YOLO detector for physical Ọ̀pẹ̀lẹ̀ shells."""

    def __init__(self, settings: AiSettings, weights_path: str) -> None:
        self._settings = settings
        self._weights_path = weights_path
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # type: ignore[import-not-found]

            self._model = YOLO(self._weights_path)
        return self._model

    def detect(self, image_bytes: bytes) -> ShellDetectionResult:
        from PIL import Image  # type: ignore[import-not-found]

        started = time.perf_counter()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        model = self._load()
        results = model.predict(img, verbose=False)

        boxes: list[DetectedBox] = []
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                xywhn = b.xywhn[0].tolist()
                cls_id = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                state: ShellLabel = CLASS_ID_TO_STATE.get(cls_id, "uncertain")
                boxes.append(
                    DetectedBox(
                        x_center=round(xywhn[0], 5),
                        y_center=round(xywhn[1], 5),
                        width=round(xywhn[2], 5),
                        height=round(xywhn[3], 5),
                        state=state,
                        confidence=round(conf, 4),
                    )
                )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return ShellDetectionResult(
            boxes=boxes,
            model_name=self._settings.ariran_model_name,
            license=self._settings.ariran_license,
            latency_ms=elapsed_ms,
        )


def build_shell_detector(settings: AiSettings):
    provider = os.getenv("ARIRAN_PROVIDER", "stub").lower()
    weights = os.getenv("ARIRAN_WEIGHTS_PATH", "")
    if provider == "yolo" and weights and Path(weights).exists():
        return YoloShellDetector(settings, weights)

    demo_mode = os.getenv("ARIRAN_DEMO_MODE", "false").lower() == "true"

    class ConfigurableStubDetector:
        def detect(self, image_bytes: bytes) -> ShellDetectionResult:
            _ = image_bytes
            return ShellDetectionResult(
                boxes=make_demo_boxes() if demo_mode else [],
                model_name=settings.ariran_model_name,
                license=settings.ariran_license,
                latency_ms=2,
            )

    return ConfigurableStubDetector()
