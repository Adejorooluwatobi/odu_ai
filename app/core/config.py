"""Configuration for the standalone `odu-ai` ML microservice."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class AiSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_name: str = "Odù AI Engine"
    app_version: str = "0.1.0"

    # Shared secret between odu-backend and odu-ai
    internal_api_key: str = "dev-internal-key"

    # Swappable LLM settings (OpenAI-compatible endpoint for hosted Qwen3 etc.)
    llm_provider: str = "stub"  # stub | openai_compatible
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model_name: str = "Qwen/Qwen3-4B-Instruct"
    llm_license: str = "Apache-2.0"

    # Swappable Vision & Voice metadata
    ariran_model_name: str = "stub-yolo11n"
    ariran_license: str = "AGPL-3.0 (non-profit phase; swap to Apache-2.0 RT-DETR for commercial)"
    ohun_stt_model: str = "stub-whisper"
    ohun_tts_model: str = "stub-mms-tts-yor"
    ohun_tts_license: str = "CC-BY-NC-4.0 (non-profit phase; replace before commercial)"


@lru_cache(maxsize=1)
def get_ai_settings() -> AiSettings:
    return AiSettings()
