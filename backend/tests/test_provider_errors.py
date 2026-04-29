from __future__ import annotations

import httpx

from backend.app.providers import ProviderRuntimeConfig, _build_provider_error_message


def test_build_provider_error_message_for_read_timeout() -> None:
    cfg = ProviderRuntimeConfig(
        provider_type="volcano_ark",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key="x",
        model="doubao-seed-2-0-pro-260215",
        temperature=0.7,
        max_tokens=512,
        timeout_seconds=90,
        max_retries=1,
    )
    msg = _build_provider_error_message(httpx.ReadTimeout("The read operation timed out"), 2, cfg)
    assert "read timeout" in msg
    assert "timeout_seconds" in msg
