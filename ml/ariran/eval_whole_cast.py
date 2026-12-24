"""Leak-Free Whole-Cast Accuracy Evaluator for Aríran (Phase 4).

Enforces two Blueprint v3 requirements:
  1. Zero split leakage: verifies that train and test photo manifests share ZERO
     `chain_id` or `session_id` pairs.
  2. Whole-cast accuracy gate >= 0.95 (all 8 shells on a cast must be right, because
     90% per-shell accuracy yields only 0.90^8 = 43% whole-cast accuracy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FILENAME_PATTERN = re.compile(r"^(chain\d+)_(sess\d+)_", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CastEvalRecord:
    filename: str
    ground_truth_signature: str  # 8-bit string
    predicted_signature: str | None  # None if low confidence / != 8 shells


@dataclass(frozen=True, slots=True)
class WholeCastMetrics:
    total_casts: int
    exact_whole_casts: int
    abstained_casts: int
    whole_cast_accuracy: float
    per_shell_accuracy: float
    passed_gate: bool


def extract_chain_and_session(filename: str) -> tuple[str, str]:
    match = FILENAME_PATTERN.match(filename)
    if not match:
        raise ValueError(
            f"Filename {filename!r} does not follow capture_protocol.md: "
            "chainNN_sessNN_<surface>_<light>_<seq>.jpg"
        )
    return match.group(1).lower(), match.group(2).lower()


def assert_no_split_leakage(train_files: list[str], test_files: list[str]) -> None:
    """Fail loudly if any capture session overlaps between train and test splits."""
    train_sessions = {extract_chain_and_session(f) for f in train_files}
    test_sessions = {extract_chain_and_session(f) for f in test_files}
    overlap = train_sessions.intersection(test_sessions)
    if overlap:
        raise ValueError(f"Data leakage detected! Shared (chain, session) pairs: {sorted(overlap)}")


def evaluate_whole_casts(
    records: list[CastEvalRecord],
    *,
    gate: float = 0.95,
) -> WholeCastMetrics:
    if not records:
        return WholeCastMetrics(0, 0, 0, 0.0, 0.0, False)

    exact = 0
    abstained = 0
    correct_shells = 0
    total_shells = len(records) * 8

    for rec in records:
        if rec.predicted_signature is None or len(rec.predicted_signature) != 8:
            abstained += 1
            continue
        if rec.predicted_signature == rec.ground_truth_signature:
            exact += 1
        correct_shells += sum(
            1
            for a, b in zip(rec.ground_truth_signature, rec.predicted_signature, strict=True)
            if a == b
        )

    whole_acc = exact / len(records)
    shell_acc = correct_shells / total_shells
    return WholeCastMetrics(
        total_casts=len(records),
        exact_whole_casts=exact,
        abstained_casts=abstained,
        whole_cast_accuracy=round(whole_acc, 4),
        per_shell_accuracy=round(shell_acc, 4),
        passed_gate=whole_acc >= gate,
    )
