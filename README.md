---
title: Odù AI Engine
emoji: 🥁
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# `odu-ai` — Stateless AI Microservice & ML Workspace

Dedicated Python ML service for **Odù AI** (ready for **Hugging Face Spaces Docker** on port `7860`):
- `app/` — FastAPI microservice (`/ai/health`, `/ai/embed`, `/ai/detect-shells`, `/ai/explain`, `/ai/transcribe`, `/ai/speak`) protected by `X-Internal-Key`
- `ml/ariran/` — *Ọ̀pẹ̀lẹ̀* capture protocol, Kaggle YOLO trainer (`train_yolo.py`), and leak-free whole-cast accuracy evaluator (`eval_whole_cast.py`)
- `ml/amoye/` — Automated golden evaluation harness (`eval_harness.py`) & open-weight LLM bake-off (`llm_bakeoff.py`)
- `ml/ohun/` — Yorùbá tone-mark voice bake-off (`voice_bakeoff.py`)
- `scripts/stage_warmup.py` — 10-minute pre-stage health & cold-start warmer for *Ọdún Ifá*

## Run Locally
```powershell
uv sync
uv run pytest -v
uv run uvicorn app.main:app --reload --port 8001
```
