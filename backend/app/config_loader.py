from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict

import yaml
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv


class AppConfig(BaseModel):
    name: str = "ai-discussion-platform"
    api_prefix: str = "/api"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = ["http://localhost:8080", "http://127.0.0.1:8080"]


class DiscussionConfig(BaseModel):
    default_rounds: int = Field(default=2, ge=1)
    max_rounds: int = Field(default=8, ge=1)
    turn_history_window: int = Field(default=6, ge=0)


class ModelDefaultsConfig(BaseModel):
    provider_type: str = "volcano_ark"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    api_key: str | None = None
    api_key_env: str = "ARK_API_KEY"
    model: str = "doubao-seed-2-0-pro-260215"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=320, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)


class RoleConfig(BaseModel):
    name: str
    system_prompt: str


class SummarizerConfig(RoleConfig):
    name: str = "Synthesizer"
    system_prompt: str = (
        "You are a user-facing AI meeting synthesizer. Read the user question, "
        "the internal multi-role discussion, and relevant prior Q&A. Extract each role's core ideas "
        "and produce a clear, direct, actionable final answer. Do not invent facts that were not discussed."
    )

class ExportConfig(BaseModel):
    max_points_per_speaker: int = Field(default=3, ge=1, le=10)
    max_chars_per_point: int = Field(default=120, ge=20, le=500)
    include_transcript: bool = True


class AnalysisConfig(BaseModel):
    system_prompt: str = (
        "You are a concise meeting analyst. Summarize transcript into actionable markdown.\n"
        "Return plain text markdown only. Keep it brief, clear, and non-repetitive."
    )
    user_template: str = (
        "Topic: {topic}\n\n"
        "Please produce a concise summary with the exact sections:\n"
        "{section_instructions}\n\n"
        "Transcript:\n"
        "{transcript_text}"
    )
    section_structure: list[str] = Field(
        default_factory=lambda: [
            "## Core Conclusions (3-5 bullets)",
            "## Key Disagreements (if any, 1-3 bullets)",
            "## Action Items (3-6 checklist items)",
        ]
    )
    max_transcript_chars: int = Field(default=12000, ge=1000, le=200000)


class Settings(BaseModel):
    app: AppConfig = AppConfig()
    discussion: DiscussionConfig = DiscussionConfig()
    model_defaults: ModelDefaultsConfig = ModelDefaultsConfig()
    export: ExportConfig = ExportConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    summarizer: SummarizerConfig = SummarizerConfig()
    roles: Dict[str, RoleConfig]


WORKSPACE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def load_settings(config_path: str | Path | None = None) -> Settings:
    if config_path:
        path = Path(config_path)
    else:
        path = WORKSPACE_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    data = _read_yaml(path)

    # Optional local override file for secrets and machine-specific settings.
    local_path = path.with_name("config.local.yaml")
    if local_path.exists():
        local_data = _read_yaml(local_path)
        data = _deep_merge_dicts(data, local_data)
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid configuration format in {path}: {exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # Load workspace .env first so os.getenv-based key resolution works in local/dev.
    load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env", override=False)
    config_path = os.getenv("APP_CONFIG_PATH")
    return load_settings(config_path=config_path)


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Top-level config in {path} must be a mapping.")
    return loaded


def _deep_merge_dicts(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(base_value, value)
        else:
            merged[key] = value
    return merged
