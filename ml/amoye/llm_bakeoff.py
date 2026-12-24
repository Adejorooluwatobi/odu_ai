"""Open-Weight LLM Bake-Off Runner for Amòye (Phase 1/2).

Benchmarks candidate Apache-2.0 / open-weight models (e.g., Qwen3-4B, Qwen3-8B,
Llama-3.2-3B) side-by-side on `data/eval/golden_qa_v1.jsonl` for Yorùbá diacritics,
grounding discipline, and latency so Track A native speakers can score outputs 1–5.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

SYSTEM_PROMPT = (
    "You are Amòye, a respectful Yorùbá cultural preservation and teaching assistant "
    "inside Odù AI. Never pretend to replace a Babaláwo. Never invent an Ẹsẹ Ifá verse. "
    "Preserve accurate Yorùbá diacritics (ẹ, ọ, ṣ, tone marks)."
)


def query_model(api_base: str, api_key: str, model: str, question: str) -> tuple[str, int]:
    started = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            f"{api_base.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 300,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            },
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
    return text, int((time.perf_counter() - started) * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-weight LLM bake-off for Amòye.")
    parser.add_argument("--api-base", default=os.getenv("LLM_API_BASE", ""))
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3-4B-Instruct", "Qwen/Qwen3-8B-Instruct"],
    )
    parser.add_argument(
        "--golden",
        default=str(Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_qa_v1.jsonl"),
    )
    parser.add_argument("--out", default="bakeoff_results.json")
    args = parser.parse_args()

    if not args.api_base or not args.api_key:
        raise SystemExit("Set --api-base and --api-key (or LLM_API_BASE / LLM_API_KEY).")

    cases = [
        json.loads(line)
        for line in Path(args.golden).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    summary: dict[str, list[dict[str, object]]] = {}
    for model in args.models:
        rows: list[dict[str, object]] = []
        for case in cases:
            answer, ms = query_model(args.api_base, args.api_key, model, str(case["question"]))
            rows.append(
                {
                    "id": case["id"],
                    "language": case["language"],
                    "question": case["question"],
                    "answer": answer,
                    "latency_ms": ms,
                    "native_speaker_score_1_to_5": None,
                }
            )
        summary[model] = rows

    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved bake-off outputs for {len(args.models)} model(s) to {args.out}")


if __name__ == "__main__":
    main()
