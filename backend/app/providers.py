from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DOUBAO_RESPONSES_MODEL_PREFIXES = ("doubao-seed-",)
DOUBAO_RESPONSES_MODEL_ALLOWLIST = {
    "doubao-seed-2-0-lite-260215",
    "doubao-seed-2-0-pro-260215",
}


@dataclass
class ProviderRuntimeConfig:
    provider_type: str
    base_url: str
    api_key: str | None
    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int


class ChatProvider(Protocol):
    def chat(self, messages: list[dict[str, str]], config: ProviderRuntimeConfig) -> str:
        """Run one chat completion and return plain text content."""


class OpenAICompatibleProvider:
    def chat(self, messages: list[dict[str, str]], config: ProviderRuntimeConfig) -> str:
        url = f"{config.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        last_error: Exception | None = None
        attempts = config.max_retries + 1
        for _ in range(attempts):
            try:
                with httpx.Client(timeout=config.timeout_seconds) as client:
                    response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                return _extract_message_content(data)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = exc
        raise RuntimeError(_build_provider_error_message(last_error, attempts, config))


class VolcanoArkProvider(OpenAICompatibleProvider):
    def chat(self, messages: list[dict[str, str]], config: ProviderRuntimeConfig) -> str:
        if _should_use_doubao_responses(config.model):
            return self._responses_chat(messages=messages, config=config)
        return super().chat(messages=messages, config=config)

    def _responses_chat(self, messages: list[dict[str, str]], config: ProviderRuntimeConfig) -> str:
        url = f"{config.base_url.rstrip('/')}/responses"
        payload: dict[str, Any] = {
            "model": config.model,
            "input": _messages_to_responses_input(messages),
            "temperature": config.temperature,
            "max_output_tokens": config.max_tokens,
        }
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        last_error: Exception | None = None
        attempts = config.max_retries + 1
        for _ in range(attempts):
            try:
                with httpx.Client(timeout=config.timeout_seconds) as client:
                    response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                return _extract_responses_text(data)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = exc
        raise RuntimeError(_build_provider_error_message(last_error, attempts, config))


def _extract_message_content(data: dict[str, Any]) -> str:
    choices = data["choices"]
    message = choices[0]["message"]
    content = message["content"]
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
        if text_parts:
            return "".join(text_parts).strip()
    raise ValueError("Unsupported provider response shape: missing textual message content.")


def _should_use_doubao_responses(model: str) -> bool:
    model_name = model.strip().lower()
    if model_name in DOUBAO_RESPONSES_MODEL_ALLOWLIST:
        return True
    return any(model_name.startswith(prefix) for prefix in DOUBAO_RESPONSES_MODEL_PREFIXES)


def _messages_to_responses_input(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role_raw = msg.get("role")
        role = role_raw if isinstance(role_raw, str) and role_raw else "user"
        content_raw = msg.get("content")
        content_text = content_raw if isinstance(content_raw, str) else str(content_raw)
        out.append({"role": role, "content": [{"type": "input_text", "text": content_text}]})
    return out


def _extract_responses_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    message_parts: list[str] = []
    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue

            text = item.get("text")
            if isinstance(text, str):
                message_parts.append(text)

            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    block_text = block.get("text")
                    if isinstance(block_text, str):
                        message_parts.append(block_text)

            summary = item.get("summary")
            if isinstance(summary, list):
                for block in summary:
                    if not isinstance(block, dict):
                        continue
                    block_text = block.get("text")
                    if isinstance(block_text, str):
                        message_parts.append(block_text)

    if message_parts:
        return "".join(message_parts).strip()
    raise ValueError("Unsupported provider response shape: missing textual message content.")


def get_provider(provider_type: str) -> ChatProvider:
    normalized = provider_type.strip().lower()
    if normalized == "openai_compatible":
        return OpenAICompatibleProvider()
    if normalized == "volcano_ark":
        return VolcanoArkProvider()
    raise ValueError(f"Unsupported provider_type: {provider_type}")


def _build_provider_error_message(
    last_error: Exception | None,
    attempts: int,
    config: ProviderRuntimeConfig,
) -> str:
    if isinstance(last_error, httpx.ReadTimeout):
        return (
            "Provider call failed after "
            f"{attempts} attempts: read timeout. "
            "Try increasing model_defaults.timeout_seconds (e.g. 120), "
            "reducing model_defaults.max_tokens (e.g. 256-512), "
            "and reducing discussion.turn_history_window."
        )
    return f"Provider call failed after {attempts} attempts: {last_error}"
