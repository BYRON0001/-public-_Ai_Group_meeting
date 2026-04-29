from __future__ import annotations

import os

from .config_loader import Settings
from .providers import ProviderRuntimeConfig
from .schemas import ProviderSettings


def resolve_provider_runtime_config(
    settings: Settings,
    override: ProviderSettings | None,
) -> ProviderRuntimeConfig:
    defaults = settings.model_defaults
    data = override or ProviderSettings()
    provider_type = data.provider_type or defaults.provider_type
    api_key_env = data.api_key_env or defaults.api_key_env
    request_api_key = _normalize_api_key(data.api_key)
    default_plain_api_key = _normalize_api_key(defaults.api_key)
    env_api_key = _normalize_api_key(os.getenv(api_key_env)) if api_key_env else None
    api_key: str | None = request_api_key or default_plain_api_key or env_api_key

    provider_type_normalized = provider_type.strip().lower()
    if provider_type_normalized == "volcano_ark":
        api_key = (
            api_key
            or _normalize_api_key(os.getenv("ARK_API_KEY"))
            or _normalize_api_key(os.getenv("API_KEY"))
        )
        if not api_key:
            raise ValueError(
                "Volcano Ark API key is missing. Set ARK_API_KEY (or API_KEY), "
                "or set provider.api_key / model_defaults.api_key."
            )
    elif provider_type_normalized == "openai_compatible":
        api_key = (
            api_key
            or _normalize_api_key(os.getenv("OPENAI_API_KEY"))
            or _normalize_api_key(os.getenv("API_KEY"))
        )

    return ProviderRuntimeConfig(
        provider_type=provider_type,
        base_url=data.base_url or defaults.base_url,
        api_key=api_key,
        model=data.model or defaults.model,
        temperature=data.temperature if data.temperature is not None else defaults.temperature,
        max_tokens=data.max_tokens if data.max_tokens is not None else defaults.max_tokens,
        timeout_seconds=(
            data.timeout_seconds if data.timeout_seconds is not None else defaults.timeout_seconds
        ),
        max_retries=data.max_retries if data.max_retries is not None else defaults.max_retries,
    )


def _normalize_api_key(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.upper() in {"EMPTY", "YOUR_ARK_API_KEY_HERE", "YOUR_OPENAI_API_KEY_HERE"}:
        return None
    return normalized
