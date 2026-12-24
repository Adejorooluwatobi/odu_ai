"""10-Minute Pre-Stage Warm-Up & Health Check for Ọdún Ifá (June 2027).

Wakes both `odu-backend` and `odu-ai` cloud containers, checks response latency,
verifies all 16 Principal Odù Golden Path bundles respond cleanly, and exits
non-zero if any critical service is unhealthy.

Usage:
    uv run python scripts/stage_warmup.py --backend-url https://<backend> --ai-url https://<space>.hf.space
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx


def check_endpoint(client: httpx.Client, label: str, url: str) -> bool:
    started = time.perf_counter()
    try:
        resp = client.get(url)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        ok = resp.status_code == 200
        status_word = "OK" if ok else f"FAIL ({resp.status_code})"
        print(f"[{status_word}] {label:<30} {elapsed_ms:>5} ms  {url}")
        return ok
    except Exception as exc:
        print(f"[ERROR] {label:<29} {url} -> {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm up Odù AI cloud services before stage demo.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ai-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()

    backend = args.backend_url.rstrip("/")
    ai = args.ai_url.rstrip("/")

    checks = [
        ("odu-backend /v1/health", f"{backend}/v1/health"),
        ("odu-ai /ai/health", f"{ai}/ai/health"),
        ("16 Principal Odù Library", f"{backend}/v1/odu?is_principal=true"),
        ("16 Principal Golden Path", f"{backend}/v1/odu/golden-path/principals"),
    ]

    all_ok = True
    with httpx.Client(timeout=30.0) as client:
        for label, url in checks:
            if not check_endpoint(client, label, url):
                all_ok = False

    verdict = "ALL GREEN — READY FOR STAGE" if all_ok else "ISSUES DETECTED — CHECK ABOVE"
    print(f"\nStage Readiness: {verdict}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
