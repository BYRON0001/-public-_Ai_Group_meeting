from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .analysis import summarize_transcript_with_model
from .config_loader import get_settings
from .exporter import export_conversation, export_discussion
from .orchestrator import DiscussionOrchestrator
from .schemas import (
    AnalyzeTranscriptRequest,
    AnalyzeTranscriptResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    ChatQuestionAnswer,
    ExportConversationRequest,
    ExportConversationResponse,
    ExportDiscussionRequest,
    ExportDiscussionResponse,
    RunDiscussionRequest,
    RunDiscussionResponse,
    SaveTranscriptRequest,
    SaveTranscriptResponse,
    VersionResponse,
)
from .storage import (
    create_conversation_id,
    load_conversation_rounds,
    save_conversation_rounds,
    save_summary_markdown,
    save_transcript_json,
)

APP_VERSION = "0.1.0"
APP_STARTED_AT = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _build_code_identifier() -> str:
    root = Path(__file__).resolve().parents[2]
    tracked = [
        root / "backend" / "app" / "main.py",
        root / "backend" / "app" / "analysis.py",
        root / "backend" / "app" / "providers.py",
        root / "backend" / "app" / "config_loader.py",
        root / "backend" / "app" / "orchestrator.py",
        root / "backend" / "app" / "provider_runtime.py",
        root / "backend" / "app" / "schemas.py",
        root / "backend" / "app" / "storage.py",
        root / "backend" / "app" / "exporter.py",
        root / "config" / "config.yaml",
    ]
    hasher = hashlib.sha256()
    for path in tracked:
        if not path.exists():
            continue
        hasher.update(str(path.relative_to(root)).encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(path.read_bytes())
        hasher.update(b"\n---\n")
    return hasher.hexdigest()[:12]


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app.name)
    code_identifier = _build_code_identifier()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.app.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    orchestrator = DiscussionOrchestrator(settings=settings)

    @app.get(f"{settings.app.api_prefix}/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": settings.app.name}

    @app.get(
        f"{settings.app.api_prefix}/version",
        response_model=VersionResponse,
    )
    def version() -> VersionResponse:
        return VersionResponse(
            service=settings.app.name,
            version=APP_VERSION,
            code_identifier=code_identifier,
            started_at=APP_STARTED_AT,
        )

    @app.post(
        f"{settings.app.api_prefix}/chat/message",
        response_model=ChatMessageResponse,
    )
    def chat_message(payload: ChatMessageRequest) -> ChatMessageResponse:
        try:
            conversation_id = payload.conversation_id or create_conversation_id()
            rounds = load_conversation_rounds(conversation_id)
            qa_history = [
                ChatQuestionAnswer(
                    round=item.round,
                    question=item.question,
                    answer=item.answer,
                )
                for item in rounds
            ]
            chat_round = orchestrator.run_chat_turn(
                payload,
                round_index=len(rounds) + 1,
                qa_history=qa_history,
            )
            rounds.append(chat_round)
            save_conversation_rounds(conversation_id=conversation_id, rounds=rounds)
            updated_qa_history = [
                ChatQuestionAnswer(
                    round=item.round,
                    question=item.question,
                    answer=item.answer,
                )
                for item in rounds
            ]
            return ChatMessageResponse(
                conversation_id=conversation_id,
                round=chat_round.round,
                question=chat_round.question,
                answer=chat_round.answer,
                discussion_trace=chat_round.discussion_trace,
                qa_history=updated_qa_history,
                provider_type=chat_round.provider_type,
                model=chat_round.model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post(
        f"{settings.app.api_prefix}/chat/export",
        response_model=ExportConversationResponse,
    )
    def export_chat(payload: ExportConversationRequest) -> ExportConversationResponse:
        try:
            export_payload = payload
            if payload.conversation_id and (not payload.rounds or not payload.qa_history):
                rounds = load_conversation_rounds(payload.conversation_id)
                qa_history = payload.qa_history or [
                    ChatQuestionAnswer(
                        round=item.round,
                        question=item.question,
                        answer=item.answer,
                    )
                    for item in rounds
                ]
                export_payload = ExportConversationRequest(
                    conversation_id=payload.conversation_id,
                    format=payload.format,
                    qa_history=qa_history,
                    rounds=payload.rounds or rounds,
                )
            if export_payload.format == "detailed" and not export_payload.rounds:
                raise ValueError("detailed export requires rounds or a known conversation_id.")
            if not export_payload.qa_history:
                raise ValueError("conversation export requires at least one Q&A item.")
            return export_conversation(export_payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        f"{settings.app.api_prefix}/discussion/run",
        response_model=RunDiscussionResponse,
    )
    def run_discussion(payload: RunDiscussionRequest) -> RunDiscussionResponse:
        try:
            return orchestrator.run(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post(
        f"{settings.app.api_prefix}/discussion/export",
        response_model=ExportDiscussionResponse,
    )
    def export_summary(payload: ExportDiscussionRequest) -> ExportDiscussionResponse:
        return export_discussion(
            payload,
            max_points_per_speaker=settings.export.max_points_per_speaker,
            max_chars_per_point=settings.export.max_chars_per_point,
            include_transcript=settings.export.include_transcript,
        )

    @app.post(
        f"{settings.app.api_prefix}/discussion/save-transcript",
        response_model=SaveTranscriptResponse,
    )
    def save_transcript(payload: SaveTranscriptRequest) -> SaveTranscriptResponse:
        file_name, file_path = save_transcript_json(
            topic=payload.topic,
            transcript=payload.transcript,
            file_name=payload.file_name,
        )
        return SaveTranscriptResponse(
            topic=payload.topic,
            file_name=file_name,
            file_path=file_path,
            turn_count=len(payload.transcript),
        )

    @app.post(
        f"{settings.app.api_prefix}/discussion/analyze",
        response_model=AnalyzeTranscriptResponse,
    )
    def analyze_transcript(payload: AnalyzeTranscriptRequest) -> AnalyzeTranscriptResponse:
        try:
            provider_type, model, summary = summarize_transcript_with_model(payload, settings=settings)
            file_name, file_path = save_summary_markdown(
                topic=payload.topic,
                summary=summary,
                provider_type=provider_type,
                model=model,
                file_name=payload.file_name,
            )
            return AnalyzeTranscriptResponse(
                topic=payload.topic,
                provider_type=provider_type,  # type: ignore[arg-type]
                model=model,
                summary=summary,
                file_name=file_name,
                file_path=file_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
