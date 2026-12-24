"""Yorùbá Voice Bake-Off Script for Ohùn (Phase 3).

Generates a structured comparison manifest so Track A native Yorùbá speakers
can rate candidate TTS & STT models (1–5) on tone-mark accuracy and natural cadence:
  - STT candidates: faster-whisper, devblockHQ/eti-yoruba-asr, Sunbird 51 African languages
  - TTS candidates: facebook/mms-tts-yor (CC-BY-NC-4.0), Kokoro/Piper (EN/FR)
"""

from __future__ import annotations

import json
from pathlib import Path

YORUBA_TONE_BENCHMARK = [
    {
        "id": "yo-tone-01",
        "text": "Èjì Ogbè ni ojú Odù àkọ́kọ́ nínú ìtàn Ifá.",
        "focus": "Principal Odù name and tonal clarity",
    },
    {
        "id": "yo-tone-02",
        "text": "Sùúrù ni baba ìwà; ẹni tí ó ní sùúrù ní ohun gbogbo.",
        "focus": "Proverb cadence and dot-below consonants (ẹ, ṣ)",
    },
    {
        "id": "yo-tone-03",
        "text": "Ọ̀pẹ̀lẹ̀ fihàn pé Ọ̀yẹ̀kú Méjì ni ó jáde lónìí.",
        "focus": "Ọ̀pẹ̀lẹ̀ and Ọ̀yẹ̀kú Méjì pronunciation",
    },
    {
        "id": "yo-tone-04",
        "text": "Igbá, ìgbà, ìgbá, àti igba ní ìtumọ̀ ọ̀tọ̀ọ̀tọ̀ ní èdè Yorùbá.",
        "focus": "Minimal-pair tone test (calabash, time, garden egg, 200)",
    },
]


def export_scoring_sheet(out_path: Path) -> None:
    payload = {
        "instructions": (
            "Listen to each generated clip and score 1 (unintelligible/wrong tone) "
            "to 5 (natural, tone-accurate Yorùbá). Gate for June 2027: mean >= 4.0."
        ),
        "candidates": [
            {"name": "facebook/mms-tts-yor", "license": "CC-BY-NC-4.0"},
            {"name": "custom-elder-recording-golden-path", "license": "recorded_consent"},
        ],
        "prompts": YORUBA_TONE_BENCHMARK,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Yorùbá voice bake-off scoring sheet to {out_path}")


if __name__ == "__main__":
    export_scoring_sheet(Path(__file__).resolve().parent / "voice_bakeoff_sheet.json")
