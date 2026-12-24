# `odu-ai` — Stateless AI Microservice & ML Workspace

Dedicated Python ML service for **Odù AI**, kept isolated from `odu-backend` so heavy ML libraries (PyTorch, YOLO, Whisper, TTS) scale independently on Hugging Face Spaces (16 GB RAM CPU / GPU).

- `app/` — FastAPI microservice (`/ai/health`, `/ai/detect-shells`, `/ai/explain`) protected by `X-Internal-Key`
- `ml/` — Kaggle training scripts & Aríran photo capture protocol (`ml/ariran/capture_protocol.md`)
- `data/eval/` — Golden evaluation benchmark (`golden_qa_v1.jsonl`)

## Run Locally
```powershell
uv sync
uv run pytest -v
uv run uvicorn app.main:app --reload --port 8001
```
