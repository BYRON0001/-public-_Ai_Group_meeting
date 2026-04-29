from __future__ import annotations

from pathlib import Path

from backend.app.config_loader import load_settings


def test_load_settings_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "\n".join(
            [
                "app:",
                "  name: test-backend",
                "  api_prefix: /api",
                "discussion:",
                "  default_rounds: 2",
                "  max_rounds: 6",
                "model_defaults:",
                "  provider_type: openai_compatible",
                "  base_url: https://example.com/v1",
                "  api_key_env: TEST_KEY",
                "  model: test-model",
                "  temperature: 0.5",
                "  max_tokens: 200",
                "  timeout_seconds: 10",
                "  max_retries: 1",
                "export:",
                "  max_points_per_speaker: 2",
                "  max_chars_per_point: 80",
                "  include_transcript: true",
                "roles:",
                "  host:",
                "    name: Host",
                "    system_prompt: prompt-host",
                "  analyst:",
                "    name: Analyst",
                "    system_prompt: prompt-analyst",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(config_file)

    assert settings.app.name == "test-backend"
    assert settings.discussion.max_rounds == 6
    assert settings.model_defaults.model == "test-model"
    assert set(settings.roles.keys()) == {"host", "analyst"}


def test_load_settings_merges_config_local_override(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    local_file = tmp_path / "config.local.yaml"

    config_file.write_text(
        "\n".join(
            [
                "app:",
                "  name: base-app",
                "discussion:",
                "  max_rounds: 6",
                "model_defaults:",
                "  provider_type: volcano_ark",
                "  api_key_env: ARK_API_KEY",
                "  model: base-model",
                "roles:",
                "  host:",
                "    name: Host",
                "    system_prompt: prompt-host",
            ]
        ),
        encoding="utf-8",
    )

    local_file.write_text(
        "\n".join(
            [
                "model_defaults:",
                "  api_key: local-plain-key",
                "  model: local-model",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(config_file)

    assert settings.app.name == "base-app"
    assert settings.model_defaults.api_key == "local-plain-key"
    assert settings.model_defaults.model == "local-model"
