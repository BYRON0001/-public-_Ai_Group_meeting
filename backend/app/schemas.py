from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ProviderType = Literal["openai_compatible", "volcano_ark"]


class ProviderSettings(BaseModel):
    provider_type: ProviderType | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0.0)
    max_retries: int | None = Field(default=None, ge=0, le=10)


class TranscriptTurn(BaseModel):
    round: int = Field(ge=1)
    speaker_key: str = Field(min_length=1)
    speaker_name: str = Field(min_length=1)
    content: str = Field(min_length=1)


class RunDiscussionRequest(BaseModel):
    topic: str = Field(min_length=1)
    rounds: int | None = Field(default=None, ge=1)
    selected_roles: list[str] | None = None
    provider: ProviderSettings | None = None

    @field_validator("selected_roles")
    @classmethod
    def validate_selected_roles(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_selected_roles(value)


class RunDiscussionResponse(BaseModel):
    topic: str
    rounds: int
    transcript: list[TranscriptTurn]
    provider_type: ProviderType
    model: str


class ExportDiscussionRequest(BaseModel):
    topic: str | None = None
    transcript: list[TranscriptTurn] = Field(min_length=1)


class SpeakerSummary(BaseModel):
    speaker_key: str
    speaker_name: str
    core_points: list[str]


class ExportDiscussionResponse(BaseModel):
    topic: str | None = None
    summary_by_speaker: list[SpeakerSummary]
    markdown: str


class ChatQuestionAnswer(BaseModel):
    round: int = Field(ge=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class ChatRound(BaseModel):
    round: int = Field(ge=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    discussion_trace: list[TranscriptTurn]
    provider_type: ProviderType
    model: str


class ChatMessageRequest(BaseModel):
    conversation_id: str | None = None
    question: str = Field(min_length=1)
    rounds: int | None = Field(default=None, ge=1)
    selected_roles: list[str] | None = None
    provider: ProviderSettings | None = None

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            return None
        return cleaned

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank.")
        return cleaned

    @field_validator("selected_roles")
    @classmethod
    def validate_selected_roles(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_selected_roles(value)


class ChatMessageResponse(BaseModel):
    conversation_id: str
    round: int = Field(ge=1)
    question: str
    answer: str
    discussion_trace: list[TranscriptTurn]
    qa_history: list[ChatQuestionAnswer]
    provider_type: ProviderType
    model: str


ConversationExportFormat = Literal["concise", "detailed"]


class ExportConversationRequest(BaseModel):
    conversation_id: str | None = None
    format: ConversationExportFormat = "concise"
    qa_history: list[ChatQuestionAnswer] = Field(default_factory=list)
    rounds: list[ChatRound] = Field(default_factory=list)


class ExportConversationResponse(BaseModel):
    conversation_id: str | None = None
    format: ConversationExportFormat
    markdown: str


class SaveTranscriptRequest(BaseModel):
    topic: str | None = None
    transcript: list[TranscriptTurn] = Field(min_length=1)
    file_name: str | None = None


class SaveTranscriptResponse(BaseModel):
    topic: str | None = None
    file_name: str
    file_path: str
    turn_count: int = Field(ge=1)


class AnalyzeTranscriptRequest(BaseModel):
    topic: str | None = None
    transcript: list[TranscriptTurn] = Field(min_length=1)
    provider: ProviderSettings | None = None
    file_name: str | None = None


class AnalyzeTranscriptResponse(BaseModel):
    topic: str | None = None
    provider_type: ProviderType
    model: str
    summary: str
    file_name: str
    file_path: str


class VersionResponse(BaseModel):
    service: str
    version: str
    code_identifier: str
    started_at: str


def _normalize_selected_roles(value: list[str] | None) -> list[str] | None:
    if value is None:
        return value
    if not value:
        raise ValueError("selected_roles must not be empty when provided.")
    deduped: list[str] = []
    seen: set[str] = set()
    for role in value:
        role_key = role.strip()
        if not role_key:
            raise ValueError("selected_roles cannot contain blank values.")
        if role_key not in seen:
            seen.add(role_key)
            deduped.append(role_key)
    return deduped
