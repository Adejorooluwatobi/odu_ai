"""FastAPI entry point for the standalone `odu-ai` ML microservice."""

from __future__ import annotations

from fastapi import FastAPI

from app.core.config import get_ai_settings
from app.routes.ai import router as ai_router


def create_app() -> FastAPI:
    settings = get_ai_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Stateless AI Engine for Odù AI (Aríran vision, Amòye grounded explainer, "
            "Ohùn voice). Authenticated via X-Internal-Key."
        ),
    )
    app.include_router(ai_router)
    return app


app = create_app()
