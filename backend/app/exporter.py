from __future__ import annotations

import re
from collections import OrderedDict

from .schemas import (
    ChatRound,
    ExportConversationRequest,
    ExportConversationResponse,
    ExportDiscussionRequest,
    ExportDiscussionResponse,
    SpeakerSummary,
    TranscriptTurn,
)


def export_discussion(
    payload: ExportDiscussionRequest,
    *,
    max_points_per_speaker: int = 3,
    max_chars_per_point: int = 120,
    include_transcript: bool = True,
) -> ExportDiscussionResponse:
    grouped: OrderedDict[tuple[str, str], list[TranscriptTurn]] = OrderedDict()
    for turn in payload.transcript:
        key = (turn.speaker_key, turn.speaker_name)
        grouped.setdefault(key, []).append(turn)

    summary_by_speaker: list[SpeakerSummary] = []
    for (speaker_key, speaker_name), turns in grouped.items():
        points = _extract_core_points(
            [turn.content for turn in turns],
            max_points=max_points_per_speaker,
            max_chars=max_chars_per_point,
        )
        summary_by_speaker.append(
            SpeakerSummary(
                speaker_key=speaker_key,
                speaker_name=speaker_name,
                core_points=points,
            )
        )

    markdown = _build_markdown(
        topic=payload.topic,
        summary=summary_by_speaker,
        transcript=payload.transcript,
        include_transcript=include_transcript,
    )
    return ExportDiscussionResponse(
        topic=payload.topic,
        summary_by_speaker=summary_by_speaker,
        markdown=markdown,
    )


def export_conversation(payload: ExportConversationRequest) -> ExportConversationResponse:
    if payload.format == "detailed":
        markdown = _build_detailed_conversation_markdown(payload.rounds)
    else:
        markdown = _build_concise_conversation_markdown(payload.qa_history)
    return ExportConversationResponse(
        conversation_id=payload.conversation_id,
        format=payload.format,
        markdown=markdown,
    )


def _extract_core_points(contents: list[str], *, max_points: int, max_chars: int) -> list[str]:
    points: list[str] = []
    seen: set[str] = set()

    for content in contents:
        chunks = re.split(r"[.!?;:\n]+", content)
        for chunk in chunks:
            normalized = " ".join(chunk.strip().split())
            if not normalized:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            points.append(normalized[:max_chars])
            if len(points) >= max_points:
                return points

    if not points and contents:
        fallback = " ".join(contents[0].strip().split())
        if fallback:
            points.append(fallback[:max_chars])
    return points


def _build_markdown(
    *,
    topic: str | None,
    summary: list[SpeakerSummary],
    transcript: list[TranscriptTurn],
    include_transcript: bool,
) -> str:
    lines: list[str] = ["# Discussion Export"]
    if topic:
        lines.extend(["", "## Topic", topic])

    lines.extend(["", "## Core Points By Speaker"])
    for speaker in summary:
        lines.append("")
        lines.append(f"### {speaker.speaker_name} (`{speaker.speaker_key}`)")
        for point in speaker.core_points:
            lines.append(f"- {point}")
        if not speaker.core_points:
            lines.append("- (No extractable point)")

    if include_transcript:
        lines.extend(["", "## Transcript"])
        for turn in transcript:
            lines.append(
                f"- Round {turn.round} | {turn.speaker_name} (`{turn.speaker_key}`): {turn.content}"
            )

    return "\n".join(lines).strip() + "\n"


def _build_concise_conversation_markdown(qa_history) -> str:
    lines: list[str] = ["# Conversation Q&A"]
    for item in qa_history:
        lines.extend(
            [
                "",
                f"## Q{item.round}",
                item.question,
                "",
                f"## A{item.round}",
                item.answer,
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _build_detailed_conversation_markdown(rounds: list[ChatRound]) -> str:
    lines: list[str] = ["# Detailed AI Meeting Conversation"]
    for item in rounds:
        lines.extend(
            [
                "",
                f"## Round {item.round}",
                "",
                "### User Question",
                item.question,
                "",
                "### Final AI Answer",
                item.answer,
                "",
                "### Internal Role Discussion",
            ]
        )
        if not item.discussion_trace:
            lines.append("- (No internal discussion captured)")
        for turn in item.discussion_trace:
            lines.append(
                f"- Discussion round {turn.round} | {turn.speaker_name} (`{turn.speaker_key}`): {turn.content}"
            )
        lines.extend(
            [
                "",
                "### Model Metadata",
                f"- Provider: {item.provider_type}",
                f"- Model: {item.model}",
            ]
        )
    return "\n".join(lines).strip() + "\n"
