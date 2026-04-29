from __future__ import annotations

from typing import Callable

from .config_loader import RoleConfig, Settings
from .provider_runtime import resolve_provider_runtime_config
from .providers import ProviderRuntimeConfig, get_provider
from .schemas import (
    ChatMessageRequest,
    ChatQuestionAnswer,
    ChatRound,
    ProviderSettings,
    RunDiscussionRequest,
    RunDiscussionResponse,
    TranscriptTurn,
)


class DiscussionOrchestrator:
    def __init__(
        self,
        settings: Settings,
        provider_factory: Callable = get_provider,
    ) -> None:
        self._settings = settings
        self._provider_factory = provider_factory

    def run(self, request: RunDiscussionRequest) -> RunDiscussionResponse:
        rounds = request.rounds or self._settings.discussion.default_rounds
        if rounds > self._settings.discussion.max_rounds:
            raise ValueError(
                f"rounds ({rounds}) exceeds max_rounds ({self._settings.discussion.max_rounds})."
            )

        role_items = self._resolve_roles(request.selected_roles)
        runtime_config = self._resolve_provider_config(request.provider)
        provider = self._provider_factory(runtime_config.provider_type)

        transcript: list[TranscriptTurn] = []
        for round_index in range(1, rounds + 1):
            for role_key, role_cfg in role_items:
                prompt = self._build_turn_prompt(
                    topic=request.topic,
                    speaker_name=role_cfg.name,
                    round_index=round_index,
                    transcript=transcript,
                    history_window=self._settings.discussion.turn_history_window,
                )
                messages = [
                    {"role": "system", "content": role_cfg.system_prompt},
                    {"role": "user", "content": prompt},
                ]
                content = provider.chat(messages=messages, config=runtime_config)
                transcript.append(
                    TranscriptTurn(
                        round=round_index,
                        speaker_key=role_key,
                        speaker_name=role_cfg.name,
                        content=content,
                    )
                )

        return RunDiscussionResponse(
            topic=request.topic,
            rounds=rounds,
            transcript=transcript,
            provider_type=runtime_config.provider_type,  # type: ignore[arg-type]
            model=runtime_config.model,
        )

    def run_chat_turn(
        self,
        request: ChatMessageRequest,
        *,
        round_index: int,
        qa_history: list[ChatQuestionAnswer],
    ) -> ChatRound:
        rounds = request.rounds or 1
        if rounds > self._settings.discussion.max_rounds:
            raise ValueError(
                f"rounds ({rounds}) exceeds max_rounds ({self._settings.discussion.max_rounds})."
            )

        role_items = self._resolve_roles(request.selected_roles)
        runtime_config = self._resolve_provider_config(request.provider)
        provider = self._provider_factory(runtime_config.provider_type)

        transcript: list[TranscriptTurn] = []
        for discussion_round in range(1, rounds + 1):
            for role_key, role_cfg in role_items:
                prompt = self._build_chat_turn_prompt(
                    question=request.question,
                    speaker_name=role_cfg.name,
                    discussion_round=discussion_round,
                    transcript=transcript,
                    history_window=self._settings.discussion.turn_history_window,
                    qa_history=qa_history,
                )
                messages = [
                    {"role": "system", "content": role_cfg.system_prompt},
                    {"role": "user", "content": prompt},
                ]
                content = provider.chat(messages=messages, config=runtime_config)
                transcript.append(
                    TranscriptTurn(
                        round=discussion_round,
                        speaker_key=role_key,
                        speaker_name=role_cfg.name,
                        content=content,
                    )
                )

        answer = provider.chat(
            messages=[
                {"role": "system", "content": self._settings.summarizer.system_prompt},
                {
                    "role": "user",
                    "content": self._build_summarizer_prompt(
                        question=request.question,
                        transcript=transcript,
                        qa_history=qa_history,
                    ),
                },
            ],
            config=runtime_config,
        )

        return ChatRound(
            round=round_index,
            question=request.question,
            answer=answer,
            discussion_trace=transcript,
            provider_type=runtime_config.provider_type,  # type: ignore[arg-type]
            model=runtime_config.model,
        )

    def _resolve_roles(self, selected_roles: list[str] | None) -> list[tuple[str, RoleConfig]]:
        roles = self._settings.roles
        if not roles:
            raise ValueError("No roles configured in config.yaml.")

        if selected_roles is None:
            return list(roles.items())

        resolved: list[tuple[str, RoleConfig]] = []
        for role_key in selected_roles:
            if role_key not in roles:
                raise ValueError(f"Unknown role key: {role_key}")
            resolved.append((role_key, roles[role_key]))
        return resolved

    def _resolve_provider_config(self, override: ProviderSettings | None) -> ProviderRuntimeConfig:
        return resolve_provider_runtime_config(self._settings, override)

    @staticmethod
    def _build_turn_prompt(
        topic: str,
        speaker_name: str,
        round_index: int,
        transcript: list[TranscriptTurn],
        history_window: int,
    ) -> str:
        if history_window <= 0:
            history_lines = []
        else:
            history_lines = [f"- {turn.speaker_name}: {turn.content}" for turn in transcript[-history_window:]]
        history_block = "\n".join(history_lines) if history_lines else "- (no prior turns)"
        return (
            f"Discussion topic: {topic}\n"
            f"Current round: {round_index}\n"
            f"Current speaker role: {speaker_name}\n"
            "Respond with one concise but substantive turn.\n"
            "Recent transcript:\n"
            f"{history_block}"
        )

    @staticmethod
    def _build_chat_turn_prompt(
        *,
        question: str,
        speaker_name: str,
        discussion_round: int,
        transcript: list[TranscriptTurn],
        history_window: int,
        qa_history: list[ChatQuestionAnswer],
    ) -> str:
        if history_window <= 0:
            history_lines = []
        else:
            history_lines = [f"- {turn.speaker_name}: {turn.content}" for turn in transcript[-history_window:]]
        history_block = "\n".join(history_lines) if history_lines else "- (no prior role discussion)"
        qa_block = DiscussionOrchestrator._render_qa_history(qa_history)
        return (
            f"User question: {question}\n"
            f"Internal discussion round: {discussion_round}\n"
            f"Current speaker role: {speaker_name}\n"
            "Discuss the question from your role perspective. Keep the turn concise, concrete, and useful for the final synthesizer.\n"
            "Prior user/AI Q&A in this conversation:\n"
            f"{qa_block}\n\n"
            "Recent internal role discussion for this question:\n"
            f"{history_block}"
        )

    @staticmethod
    def _build_summarizer_prompt(
        *,
        question: str,
        transcript: list[TranscriptTurn],
        qa_history: list[ChatQuestionAnswer],
    ) -> str:
        qa_block = DiscussionOrchestrator._render_qa_history(qa_history)
        trace_lines = [
            f"- {turn.speaker_name} ({turn.speaker_key}), discussion round {turn.round}: {turn.content}"
            for turn in transcript
        ]
        trace_block = "\n".join(trace_lines) if trace_lines else "- (no internal discussion)"
        return (
            f"User question: {question}\n\n"
            "Prior user/AI Q&A in this conversation:\n"
            f"{qa_block}\n\n"
            "Internal multi-role discussion for this question:\n"
            f"{trace_block}\n\n"
            "Write the final user-facing answer. First synthesize the key ideas raised by the roles, "
            "then give a clear answer or recommendation. Do not mention hidden chain-of-thought; "
            "present the discussion as a concise meeting synthesis."
        )

    @staticmethod
    def _render_qa_history(qa_history: list[ChatQuestionAnswer]) -> str:
        if not qa_history:
            return "- (no prior Q&A)"
        lines: list[str] = []
        for item in qa_history[-6:]:
            lines.append(f"- Q{item.round}: {item.question}")
            lines.append(f"  A{item.round}: {item.answer}")
        return "\n".join(lines)
