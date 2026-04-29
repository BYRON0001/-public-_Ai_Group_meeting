from __future__ import annotations

import pytest

from backend.app.analysis import _render_analysis_user_prompt


def test_render_analysis_user_prompt_with_custom_template() -> None:
    rendered = _render_analysis_user_prompt(
        template="TOPIC={topic}\nSECTIONS:\n{section_instructions}\nTXT={transcript_text}",
        topic="My Topic",
        transcript_text="Line A",
        section_instructions="1) A\n2) B",
    )
    assert "TOPIC=My Topic" in rendered
    assert "1) A" in rendered
    assert "TXT=Line A" in rendered


def test_render_analysis_user_prompt_requires_placeholders() -> None:
    rendered = _render_analysis_user_prompt(
        template="Topic only: {topic}",
        topic="My Topic",
        transcript_text="Line A",
        section_instructions="1) A",
    )
    assert "My Topic" in rendered
    assert "Transcript:\nLine A" in rendered
