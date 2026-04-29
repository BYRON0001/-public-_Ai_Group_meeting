from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass
from typing import Any
from urllib import error, request


DOUBAO_DEFAULT_API_BASE = "https://ark.cn-beijing.volces.com/api/v3"
DOUBAO_RESPONSES_MODEL_PREFIXES = ("doubao-seed-",)
DOUBAO_RESPONSES_MODEL_ALLOWLIST = {"doubao-seed-2-0-lite-260215"}
API_KEY_PLACEHOLDERS = {
    "",
    "EMPTY",
    "YOUR_ARK_API_KEY_HERE",
    "YOUR_OPENAI_API_KEY_HERE",
}


class InferenceError(RuntimeError):
    """Raised when model backend inference fails."""


@dataclass
class InferenceConfig:
    backend: str = "ollama"
    model: str = "qwen2.5:7b-instruct"
    api_base: str = "http://127.0.0.1:11434"
    api_key: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1200
    timeout_sec: int = 60
    step_logger: Any = None


def _normalize_api_key(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if normalized in API_KEY_PLACEHOLDERS:
        return None
    return normalized


def _extract_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise InferenceError("Model response does not contain a valid JSON object.")


def _http_post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout_sec: int
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url=url, data=data, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise InferenceError(
            f"HTTP {exc.code} from backend: {body[:500]}"
        ) from exc
    except socket.timeout as exc:
        raise InferenceError(
            "Request timed out while waiting for backend response. "
            "Try increasing --timeout-sec (e.g. 180 or 300)."
        ) from exc
    except TimeoutError as exc:
        raise InferenceError(
            "Request timed out while waiting for backend response. "
            "Try increasing --timeout-sec (e.g. 180 or 300)."
        ) from exc
    except error.URLError as exc:
        raise InferenceError(f"Cannot reach backend: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InferenceError(f"Backend returned invalid JSON: {exc}") from exc


def _chat_completions_request(
    messages: list[dict[str, Any]],
    cfg: InferenceConfig,
    api_base: str,
    api_key: str,
    response_shape_name: str,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": messages,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = _http_post_json(url, payload, headers, cfg.timeout_sec)
    try:
        content = resp["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(
            f"Unexpected {response_shape_name} response shape: {resp}"
        ) from exc

    if isinstance(content, list):
        text = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    else:
        text = str(content)
    return text


def _messages_to_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role_raw = msg.get("role")
        role = role_raw if isinstance(role_raw, str) and role_raw else "user"

        raw_content = msg.get("content")
        blocks: list[dict[str, Any]] = []
        if isinstance(raw_content, str):
            blocks.append({"type": "input_text", "text": raw_content})
        elif isinstance(raw_content, dict):
            block_type = raw_content.get("type")
            if block_type == "input_image" and isinstance(raw_content.get("image_url"), str):
                blocks.append({"type": "input_image", "image_url": raw_content["image_url"]})
            elif isinstance(raw_content.get("text"), str):
                blocks.append({"type": "input_text", "text": raw_content["text"]})
            else:
                blocks.append({"type": "input_text", "text": str(raw_content)})
        elif isinstance(raw_content, list):
            for block in raw_content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "input_image" and isinstance(block.get("image_url"), str):
                    blocks.append({"type": "input_image", "image_url": block["image_url"]})
                    continue
                if block_type in {"input_text", "text"} and isinstance(block.get("text"), str):
                    blocks.append({"type": "input_text", "text": block["text"]})
                    continue
            if not blocks:
                blocks.append({"type": "input_text", "text": str(raw_content)})
        else:
            blocks.append({"type": "input_text", "text": str(raw_content)})

        out.append({"role": role, "content": blocks})
    return out


def _extract_text_from_responses_response(
    resp: dict[str, Any], response_shape_name: str
) -> str:
    output_text = resp.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    message_parts: list[str] = []
    fallback_parts: list[str] = []
    summary_parts: list[str] = []
    output = resp.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    text = block.get("text")
                    if isinstance(text, str):
                        if item_type == "message":
                            message_parts.append(text)
                        else:
                            fallback_parts.append(text)
            text = item.get("text")
            if isinstance(text, str):
                if item_type == "message":
                    message_parts.append(text)
                else:
                    fallback_parts.append(text)
            summary = item.get("summary")
            if isinstance(summary, list):
                for block in summary:
                    if not isinstance(block, dict):
                        continue
                    text = block.get("text")
                    if isinstance(text, str):
                        summary_parts.append(text)

    if message_parts:
        return "".join(message_parts)
    if fallback_parts:
        return "".join(fallback_parts)
    if summary_parts:
        return "".join(summary_parts)

    incomplete = resp.get("incomplete_details")
    if isinstance(incomplete, dict):
        reason = incomplete.get("reason")
        if isinstance(reason, str) and reason:
            raise InferenceError(
                f"{response_shape_name} response is incomplete (reason={reason}). "
                "Try increasing --max-tokens."
            )

    raise InferenceError(
        f"Unexpected {response_shape_name} response shape: {resp}"
    )


def _responses_is_incomplete_length(resp: dict[str, Any]) -> bool:
    incomplete = resp.get("incomplete_details")
    if not isinstance(incomplete, dict):
        return False
    return incomplete.get("reason") == "length"


def _responses_has_message_like_output(resp: dict[str, Any]) -> bool:
    output_text = resp.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return True

    output = resp.get("output")
    if not isinstance(output, list):
        return False
    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            return True
        content = item.get("content")
        if isinstance(content, list) and content:
            return True
    return False


def _responses_request(
    messages: list[dict[str, Any]],
    cfg: InferenceConfig,
    api_base: str,
    api_key: str,
    response_shape_name: str,
) -> str:
    url = api_base.rstrip("/") + "/responses"
    payload = {
        "model": cfg.model,
        "input": _messages_to_responses_input(messages),
        "temperature": cfg.temperature,
        "max_output_tokens": cfg.max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = _http_post_json(url, payload, headers, cfg.timeout_sec)

    if _responses_is_incomplete_length(resp) and not _responses_has_message_like_output(resp):
        retry_max = min(max(cfg.max_tokens * 3, cfg.max_tokens + 1024), 8192)
        if retry_max > cfg.max_tokens:
            retry_payload = dict(payload)
            retry_payload["max_output_tokens"] = retry_max
            resp = _http_post_json(url, retry_payload, headers, cfg.timeout_sec)

    return _extract_text_from_responses_response(resp, response_shape_name)


def _openai_compatible_chat(messages: list[dict[str, Any]], cfg: InferenceConfig) -> str:
    api_key = (
        _normalize_api_key(cfg.api_key)
        or _normalize_api_key(os.environ.get("OPENAI_API_KEY"))
        or _normalize_api_key(os.environ.get("API_KEY"))
        or "EMPTY"
    )
    return _chat_completions_request(
        messages=messages,
        cfg=cfg,
        api_base=cfg.api_base,
        api_key=api_key,
        response_shape_name="openai-compatible",
    )


def _should_use_doubao_responses(model: str) -> bool:
    model_name = model.strip().lower()
    if model_name in DOUBAO_RESPONSES_MODEL_ALLOWLIST:
        return True
    return any(model_name.startswith(prefix) for prefix in DOUBAO_RESPONSES_MODEL_PREFIXES)


def _doubao_chat(messages: list[dict[str, Any]], cfg: InferenceConfig) -> str:
    api_base = cfg.api_base
    if not api_base or api_base == "http://127.0.0.1:11434":
        api_base = DOUBAO_DEFAULT_API_BASE
    api_key = (
        _normalize_api_key(cfg.api_key)
        or _normalize_api_key(os.environ.get("ARK_API_KEY"))
        or _normalize_api_key(os.environ.get("API_KEY"))
    )
    if not api_key:
        raise InferenceError(
            "Doubao API key is missing. Set ARK_API_KEY (or API_KEY) in .env, "
            "or pass --api-key."
        )
    if _should_use_doubao_responses(cfg.model):
        return _responses_request(
            messages=messages,
            cfg=cfg,
            api_base=api_base,
            api_key=api_key,
            response_shape_name="doubao-responses",
        )
    return _chat_completions_request(
        messages=messages,
        cfg=cfg,
        api_base=api_base,
        api_key=api_key,
        response_shape_name="doubao",
    )


def _ollama_chat(messages: list[dict[str, Any]], cfg: InferenceConfig) -> str:
    url = cfg.api_base.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
        },
        "messages": messages,
    }
    headers = {"Content-Type": "application/json"}
    resp = _http_post_json(url, payload, headers, cfg.timeout_sec)
    try:
        content = resp["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(f"Unexpected ollama response shape: {resp}") from exc
    return str(content)


def chat_text(messages: list[dict[str, Any]], cfg: InferenceConfig) -> str:
    if cfg.backend == "openai_compatible":
        return _openai_compatible_chat(messages, cfg)
    if cfg.backend == "doubao":
        return _doubao_chat(messages, cfg)
    if cfg.backend == "ollama":
        return _ollama_chat(messages, cfg)
    raise InferenceError(f"Unsupported backend: {cfg.backend}")


def chat_json(messages: list[dict[str, Any]], cfg: InferenceConfig) -> dict[str, Any]:
    return _extract_json_object(chat_text(messages, cfg))
