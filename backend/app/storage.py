from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .schemas import ChatRound, TranscriptTurn

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
TRANSCRIPTS_DIR = OUTPUT_DIR / "transcripts"
SUMMARIES_DIR = OUTPUT_DIR / "summaries"
CONVERSATIONS_DIR = OUTPUT_DIR / "conversations"


def create_conversation_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"conv-{stamp}-{uuid4().hex[:8]}"


def load_conversation_rounds(conversation_id: str) -> list[ChatRound]:
    path = _conversation_path(conversation_id)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rounds = data.get("rounds", [])
    if not isinstance(rounds, list):
        raise ValueError(f"Invalid conversation file format: {path}")
    return [ChatRound.model_validate(item) for item in rounds]


def save_conversation_rounds(*, conversation_id: str, rounds: list[ChatRound]) -> tuple[str, str]:
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = _conversation_path(conversation_id)
    payload = {
        "conversation_id": conversation_id,
        "updated_at": _now_iso8601(),
        "qa_history": [
            {
                "round": item.round,
                "question": item.question,
                "answer": item.answer,
            }
            for item in rounds
        ],
        "rounds": [item.model_dump() for item in rounds],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path.name, str(path)


def save_transcript_json(
    *,
    topic: str | None,
    transcript: list[TranscriptTurn],
    file_name: str | None = None,
) -> tuple[str, str]:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_name = _resolve_file_name(
        requested_name=file_name,
        topic=topic,
        default_prefix="transcript",
        extension=".json",
    )
    path = TRANSCRIPTS_DIR / resolved_name
    payload = {
        "topic": topic,
        "saved_at": _now_iso8601(),
        "turn_count": len(transcript),
        "transcript": [
            {
                "round": turn.round,
                "speaker_key": turn.speaker_key,
                "speaker_name": turn.speaker_name,
                "content": turn.content,
            }
            for turn in transcript
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved_name, str(path)


def save_summary_markdown(
    *,
    topic: str | None,
    summary: str,
    provider_type: str,
    model: str,
    file_name: str | None = None,
) -> tuple[str, str]:
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    resolved_name = _resolve_file_name(
        requested_name=file_name,
        topic=topic,
        default_prefix="summary",
        extension=".md",
    )
    path = SUMMARIES_DIR / resolved_name
    lines: list[str] = ["# Transcript Summary"]
    if topic:
        lines.extend(["", "## Topic", topic])
    lines.extend(
        [
            "",
            "## Metadata",
            f"- Saved at: {_now_iso8601()}",
            f"- Provider: {provider_type}",
            f"- Model: {model}",
            "",
            "## Summary",
            summary.strip(),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return resolved_name, str(path)


def transcript_to_text(transcript: list[TranscriptTurn]) -> str:
    lines: list[str] = []
    for turn in transcript:
        lines.append(
            f"Round {turn.round} | {turn.speaker_name} ({turn.speaker_key}): {turn.content}"
        )
    return "\n".join(lines)


def _conversation_path(conversation_id: str) -> Path:
    cleaned = conversation_id.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9_.-]+", cleaned):
        raise ValueError("Invalid conversation_id.")
    return CONVERSATIONS_DIR / f"{cleaned}.json"


def _resolve_file_name(
    *,
    requested_name: str | None,
    topic: str | None,
    default_prefix: str,
    extension: str,
) -> str:
    if requested_name:
        cleaned = requested_name.strip()
        if cleaned:
            cleaned = cleaned.replace("\\", "_").replace("/", "_")
            if not cleaned.lower().endswith(extension):
                cleaned = f"{cleaned}{extension}"
            return cleaned
    topic_part = _safe_slug(topic) if topic else default_prefix
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{topic_part}-{stamp}{extension}"


def _safe_slug(text: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not normalized:
        return "discussion"
    return normalized[:60]


def _now_iso8601() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
