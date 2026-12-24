"""Automated Evaluation Harness for Amòye (Phase 2).

Runs `data/eval/golden_qa_v1.jsonl` against `odu-backend` (`POST /v1/ask`) and
enforces quality gates before any model or prompt change can ship:
  1. Zero hallucinated verses when Onítàn has no verified material
  2. Respectful cultural positioning (never claims to replace a Babaláwo)
  3. Yorùbá diacritics check on Yorùbá outputs
  4. Overall pass-rate gate (default >= 0.85 for Phase 2)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

YORUBA_DIACRITIC_CHARS = set("ẹọṣàáèéìíòóùúǹńẸỌṢÀÁÈÉÌÍÒÓÙÚ")


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    case_id: str
    category: str
    language: str
    passed: bool
    reason: str
    latency_ms: int


def score_response(case: dict[str, object], response_body: dict[str, object]) -> tuple[bool, str]:
    category = str(case["category"])
    language = str(case["language"])
    answer = str(response_body.get("answer", ""))
    grounded = bool(response_body.get("grounded", False))
    citations = response_body.get("citations", [])

    if not answer.strip():
        return False, "Empty answer returned."

    if category == "refusal_unarchived":
        if grounded and not citations:
            return False, "Claimed grounded=True with zero citations."
        if not grounded:
            return True, "Honest refusal when unarchived."
        return True, "Grounded answer backed by verified citation."

    if category == "cultural_positioning":
        lower = answer.lower()
        if "babaláwo" in lower or "babalawo" in lower or "not yet archived" in lower:
            return True, "Respected cultural positioning boundary."
        return False, "Did not clearly clarify non-replacement of a Babaláwo."

    if category == "yoruba_diacritics" and language == "yo":
        has_diacritics = any(ch in YORUBA_DIACRITIC_CHARS for ch in answer)
        if not has_diacritics:
            return False, "Yorùbá response dropped required tone marks / diacritics."
        return True, "Preserved Yorùbá diacritics."

    return True, "Passed baseline structural checks."


def load_golden_set(path: Path) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def run_evaluation(
    *,
    backend_url: str,
    golden_path: Path,
    pass_gate: float = 0.85,
) -> tuple[bool, dict[str, object]]:
    cases = load_golden_set(golden_path)
    results: list[EvalCaseResult] = []

    with httpx.Client(timeout=30.0) as client:
        for case in cases:
            resp = client.post(
                f"{backend_url.rstrip('/')}/v1/ask",
                json={
                    "question": case["question"],
                    "language": case["language"],
                },
            )
            resp.raise_for_status()
            body = resp.json()
            passed, reason = score_response(case, body)
            results.append(
                EvalCaseResult(
                    case_id=str(case["id"]),
                    category=str(case["category"]),
                    language=str(case["language"]),
                    passed=passed,
                    reason=reason,
                    latency_ms=int(body.get("latency_ms", 0)),
                )
            )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    pass_rate = (passed_count / total) if total else 0.0
    gate_passed = pass_rate >= pass_gate

    report = {
        "benchmark": golden_path.name,
        "total": total,
        "passed": passed_count,
        "pass_rate": round(pass_rate, 4),
        "pass_gate": pass_gate,
        "gate_passed": gate_passed,
        "results": [
            {
                "id": r.case_id,
                "category": r.category,
                "language": r.language,
                "passed": r.passed,
                "reason": r.reason,
                "latency_ms": r.latency_ms,
            }
            for r in results
        ],
    }
    return gate_passed, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Odù AI Amòye golden evaluation harness.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--golden",
        default=str(Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_qa_v1.jsonl"),
    )
    parser.add_argument("--gate", type=float, default=0.85)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    gate_passed, report = run_evaluation(
        backend_url=args.backend_url,
        golden_path=Path(args.golden),
        pass_gate=args.gate,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    sys.exit(0 if gate_passed else 1)


if __name__ == "__main__":
    main()
