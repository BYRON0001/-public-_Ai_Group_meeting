from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.schemas import ChatRound, TranscriptTurn
from backend.app.storage import load_conversation_rounds, save_conversation_rounds, save_summary_markdown, save_transcript_json, transcript_to_text


def _sample_transcript() -> list[TranscriptTurn]:
    return [
        TranscriptTurn(round=1, speaker_key="host", speaker_name="Host", content="Define goal."),
        TranscriptTurn(round=1, speaker_key="analyst", speaker_name="Analyst", content="Compare options."),
    ]


def test_save_transcript_json_writes_file() -> None:
    transcript = _sample_transcript()
    with tempfile.TemporaryDirectory() as td:
        from backend.app import storage

        storage.TRANSCRIPTS_DIR = Path(td) / "transcripts"
        file_name, file_path = save_transcript_json(topic="Test Topic", transcript=transcript)
        path = Path(file_path)

        assert file_name.endswith(".json")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Test Topic" in content
        assert "Define goal." in content


def test_save_summary_markdown_writes_file() -> None:
    with tempfile.TemporaryDirectory() as td:
        from backend.app import storage

        storage.SUMMARIES_DIR = Path(td) / "summaries"
        file_name, file_path = save_summary_markdown(
            topic="Topic",
            summary="## Core Conclusions\n- Done",
            provider_type="volcano_ark",
            model="doubao-seed-2-0-pro-260215",
        )
        path = Path(file_path)

        assert file_name.endswith(".md")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Transcript Summary" in content
        assert "## Core Conclusions" in content


def test_transcript_to_text() -> None:
    text = transcript_to_text(_sample_transcript())
    assert "Round 1 | Host (host): Define goal." in text


def test_save_transcript_endpoint() -> None:
    app = create_app()
    client = TestClient(app)
    payload = {
        "topic": "My Topic",
        "transcript": [
            {
                "round": 1,
                "speaker_key": "host",
                "speaker_name": "Host",
                "content": "A",
            }
        ],
    }
    response = client.post("/api/discussion/save-transcript", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["turn_count"] == 1
    assert data["file_name"].endswith(".json")
    assert Path(data["file_path"]).exists()


def test_analyze_endpoint_with_fake_provider(monkeypatch) -> None:
    from backend.app import analysis
    from backend.app import storage

    class _FakeProvider:
        def chat(self, messages, config):
            return "## Core Conclusions\n- concise"

    monkeypatch.setattr(analysis, "get_provider", lambda _: _FakeProvider())
    with tempfile.TemporaryDirectory() as td:
        storage.SUMMARIES_DIR = Path(td) / "summaries"
        app = create_app()
        client = TestClient(app)
        payload = {
            "topic": "My Topic",
            "transcript": [
                {
                    "round": 1,
                    "speaker_key": "host",
                    "speaker_name": "Host",
                    "content": "A",
                }
            ],
            "provider": {
                "provider_type": "openai_compatible",
                "base_url": "https://example.com/v1",
                "model": "test-model",
            },
        }
        response = client.post("/api/discussion/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["summary"].startswith("## Core Conclusions")
        assert data["file_name"].endswith(".md")
        assert Path(data["file_path"]).exists()

def _sample_chat_round(round_index: int = 1) -> ChatRound:
    return ChatRound(
        round=round_index,
        question=f"Question {round_index}?",
        answer=f"Answer {round_index}.",
        discussion_trace=[
            TranscriptTurn(
                round=1,
                speaker_key="host",
                speaker_name="Host",
                content=f"Internal idea {round_index}.",
            )
        ],
        provider_type="volcano_ark",
        model="fake-model",
    )


def test_conversation_rounds_save_and_load() -> None:
    from backend.app import storage

    with tempfile.TemporaryDirectory() as td:
        storage.CONVERSATIONS_DIR = Path(td) / "conversations"
        file_name, file_path = save_conversation_rounds(
            conversation_id="conv-test",
            rounds=[_sample_chat_round()],
        )
        loaded = load_conversation_rounds("conv-test")

        assert file_name == "conv-test.json"
        assert Path(file_path).exists()
        assert len(loaded) == 1
        assert loaded[0].question == "Question 1?"
        assert loaded[0].discussion_trace[0].content == "Internal idea 1."
        with pytest.raises(ValueError, match="Invalid conversation_id"):
            load_conversation_rounds("../bad")


def test_chat_message_endpoint_creates_and_appends_conversation(monkeypatch) -> None:
    from backend.app import main
    from backend.app import storage

    class _FakeOrchestrator:
        def __init__(self, settings) -> None:
            self.settings = settings

        def run_chat_turn(self, request, *, round_index, qa_history):
            assert round_index == len(qa_history) + 1
            return ChatRound(
                round=round_index,
                question=request.question,
                answer=f"Final answer {round_index}.",
                discussion_trace=[
                    TranscriptTurn(
                        round=1,
                        speaker_key="host",
                        speaker_name="Host",
                        content=f"Internal trace {round_index}.",
                    )
                ],
                provider_type="volcano_ark",
                model="fake-model",
            )

    monkeypatch.setattr(main, "DiscussionOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(main, "create_conversation_id", lambda: "conv-endpoint")
    with tempfile.TemporaryDirectory() as td:
        storage.CONVERSATIONS_DIR = Path(td) / "conversations"
        app = create_app()
        client = TestClient(app)

        first = client.post("/api/chat/message", json={"question": "First question?"})
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["conversation_id"] == "conv-endpoint"
        assert first_data["round"] == 1
        assert first_data["answer"] == "Final answer 1."
        assert len(first_data["qa_history"]) == 1

        second = client.post(
            "/api/chat/message",
            json={"conversation_id": "conv-endpoint", "question": "Second question?"},
        )
        assert second.status_code == 200
        second_data = second.json()
        assert second_data["round"] == 2
        assert len(second_data["qa_history"]) == 2
        assert second_data["qa_history"][0]["question"] == "First question?"
        assert load_conversation_rounds("conv-endpoint")[1].answer == "Final answer 2."


def test_chat_export_endpoint_supports_concise_and_detailed_formats() -> None:
    from backend.app import storage

    with tempfile.TemporaryDirectory() as td:
        storage.CONVERSATIONS_DIR = Path(td) / "conversations"
        save_conversation_rounds(
            conversation_id="conv-export",
            rounds=[_sample_chat_round()],
        )
        app = create_app()
        client = TestClient(app)

        concise = client.post(
            "/api/chat/export",
            json={"conversation_id": "conv-export", "format": "concise"},
        )
        assert concise.status_code == 200
        concise_markdown = concise.json()["markdown"]
        assert "# Conversation Q&A" in concise_markdown
        assert "Question 1?" in concise_markdown
        assert "Answer 1." in concise_markdown
        assert "Internal idea 1." not in concise_markdown

        detailed = client.post(
            "/api/chat/export",
            json={"conversation_id": "conv-export", "format": "detailed"},
        )
        assert detailed.status_code == 200
        detailed_markdown = detailed.json()["markdown"]
        assert "# Detailed AI Meeting Conversation" in detailed_markdown
        assert "Final AI Answer" in detailed_markdown
        assert "Internal idea 1." in detailed_markdown

