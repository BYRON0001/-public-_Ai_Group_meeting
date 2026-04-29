from __future__ import annotations

import pytest

from backend.app.config_loader import load_settings
from backend.app.orchestrator import DiscussionOrchestrator
from backend.app.providers import ProviderRuntimeConfig
from backend.app.schemas import ChatMessageRequest, ChatQuestionAnswer, ProviderSettings, RunDiscussionRequest


class _FakeProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.messages: list[list[dict[str, str]]] = []
        self.configs: list[ProviderRuntimeConfig] = []

    def chat(self, messages: list[dict[str, str]], config: ProviderRuntimeConfig) -> str:
        self.calls += 1
        self.messages.append(messages)
        self.configs.append(config)
        return f"fake-turn-{self.calls}"


def test_orchestrator_generates_expected_turn_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARK_API_KEY", "test-ark-key")
    settings = load_settings()
    provider = _FakeProvider()

    orchestrator = DiscussionOrchestrator(settings=settings, provider_factory=lambda _: provider)
    request = RunDiscussionRequest(
        topic="Should we adopt retrieval-augmented generation for weekly reports?",
        rounds=1,
        selected_roles=["host", "analyst"],
    )
    result = orchestrator.run(request)

    assert result.rounds == 1
    assert len(result.transcript) == 2
    assert result.transcript[0].speaker_key == "host"
    assert result.transcript[1].speaker_key == "analyst"
    assert result.transcript[0].content == "fake-turn-1"
    assert result.transcript[1].content == "fake-turn-2"


def test_orchestrator_resolves_ark_api_key_from_fallback_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()
    settings.model_defaults.api_key = None
    settings.model_defaults.api_key_env = "CUSTOM_ARK_ENV"
    orchestrator = DiscussionOrchestrator(settings=settings, provider_factory=lambda _: _FakeProvider())
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv(settings.model_defaults.api_key_env, raising=False)
    monkeypatch.setenv("ARK_API_KEY", "ark-key-from-env")

    runtime = orchestrator._resolve_provider_config(None)

    assert runtime.provider_type == "volcano_ark"
    assert runtime.api_key == "ark-key-from-env"


def test_orchestrator_resolve_api_key_precedence_request_then_defaults_then_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()
    settings.model_defaults.api_key = "default-plain-key"
    settings.model_defaults.api_key_env = "ARK_API_KEY"
    orchestrator = DiscussionOrchestrator(settings=settings, provider_factory=lambda _: _FakeProvider())
    monkeypatch.setenv("ARK_API_KEY", "env-key")

    runtime_default = orchestrator._resolve_provider_config(None)
    assert runtime_default.api_key == "default-plain-key"

    runtime_request = orchestrator._resolve_provider_config(
        ProviderSettings(api_key="request-key")
    )
    assert runtime_request.api_key == "request-key"


def test_orchestrator_raises_when_ark_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()
    settings.model_defaults.api_key = None
    orchestrator = DiscussionOrchestrator(settings=settings, provider_factory=lambda _: _FakeProvider())
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv(settings.model_defaults.api_key_env, raising=False)

    with pytest.raises(ValueError, match="Volcano Ark API key is missing"):
        orchestrator._resolve_provider_config(None)

def test_chat_turn_runs_discussion_roles_then_summarizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARK_API_KEY", "test-ark-key")
    settings = load_settings()
    settings.summarizer.system_prompt = "summarizer-system"
    provider = _FakeProvider()
    orchestrator = DiscussionOrchestrator(settings=settings, provider_factory=lambda _: provider)
    request = ChatMessageRequest(
        question="How should we plan a continuous AI meeting product?",
        rounds=1,
        selected_roles=["host", "analyst"],
    )
    qa_history = [
        ChatQuestionAnswer(
            round=1,
            question="What did we decide earlier?",
            answer="Keep prior Q&A visible.",
        )
    ]

    result = orchestrator.run_chat_turn(request, round_index=2, qa_history=qa_history)

    assert provider.calls == 3
    assert result.round == 2
    assert result.question == request.question
    assert result.answer == "fake-turn-3"
    assert [turn.speaker_key for turn in result.discussion_trace] == ["host", "analyst"]
    assert [turn.content for turn in result.discussion_trace] == ["fake-turn-1", "fake-turn-2"]
    assert provider.messages[0][0]["content"] == settings.roles["host"].system_prompt
    assert provider.messages[1][0]["content"] == settings.roles["analyst"].system_prompt
    assert provider.messages[2][0]["content"] == "summarizer-system"
    assert "What did we decide earlier?" in provider.messages[0][1]["content"]
    assert "fake-turn-1" in provider.messages[2][1]["content"]
    assert "fake-turn-2" in provider.messages[2][1]["content"]

