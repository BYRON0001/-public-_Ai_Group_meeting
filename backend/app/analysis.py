from __future__ import annotations

from .config_loader import Settings
from .provider_runtime import resolve_provider_runtime_config
from .providers import get_provider
from .schemas import AnalyzeTranscriptRequest
from .storage import transcript_to_text


def summarize_transcript_with_model(
    payload: AnalyzeTranscriptRequest,
    *,
    settings: Settings,
) -> tuple[str, str, str]:
    runtime = resolve_provider_runtime_config(settings, payload.provider)
    provider = get_provider(runtime.provider_type)
    transcript_text = transcript_to_text(payload.transcript)
    if len(transcript_text) > settings.analysis.max_transcript_chars:
        transcript_text = transcript_text[: settings.analysis.max_transcript_chars]
    topic = payload.topic or "Untitled discussion"

    section_instructions = "\n".join(
        f"{idx}) {item}" for idx, item in enumerate(settings.analysis.section_structure, start=1)
    )
    system_prompt = settings.analysis.system_prompt
    user_prompt = _render_analysis_user_prompt(
        template=settings.analysis.user_template,
        topic=topic,
        transcript_text=transcript_text,
        section_instructions=section_instructions,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    summary = provider.chat(messages=messages, config=runtime).strip()
    if not summary:
        raise ValueError("Model returned an empty summary for transcript analysis.")
    return runtime.provider_type, runtime.model, summary


def _render_analysis_user_prompt(
    *,
    template: str,
    topic: str,
    transcript_text: str,
    section_instructions: str,
) -> str:
    safe_template = template
    if "{topic}" not in safe_template:
        safe_template = f"Topic: {{topic}}\n\n{safe_template}"
    if "{transcript_text}" not in safe_template:
        safe_template = f"{safe_template}\n\nTranscript:\n{{transcript_text}}"
    if "{section_instructions}" in safe_template and not section_instructions.strip():
        safe_template = safe_template.replace("{section_instructions}", "")
    return safe_template.format(
        topic=topic,
        transcript_text=transcript_text,
        section_instructions=section_instructions,
    )
