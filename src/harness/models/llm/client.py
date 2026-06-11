from __future__ import annotations

import asyncio
import logging
import os
import random
from dataclasses import dataclass

import httpx

from ...config import ModelConfig
from ...errors import ModelError

log = logging.getLogger(__name__)
DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class LLMResponse:
    text: str
    total_tokens: int | None
    raw: dict                      # small audit payload (usage + reported model)


class AsyncLLMClient:
    """OpenAI-compatible chat client. `transport` injectable -> tests use
    httpx.MockTransport (sync handlers work with AsyncClient) and never touch the net.
    Never log the Authorization header or payloads above DEBUG."""

    def __init__(self, mc: ModelConfig, transport: httpx.AsyncBaseTransport | None = None):
        key = os.environ.get("LLM_API_KEY")
        if not key:
            log.warning("LLM_API_KEY not set; sending placeholder (fine for local servers).")
            key = "not-needed"
        self.model_id = mc.model_id
        self.temperature, self.max_tokens = mc.temperature, mc.max_tokens
        self.base_url = mc.base_url or DEFAULT_BASE_URL   # YAML value is env-interpolated
        self._client = httpx.AsyncClient(
            base_url=self.base_url, timeout=httpx.Timeout(mc.timeout_s),
            headers={"Authorization": f"Bearer {key}"}, transport=transport)

    async def complete(self, prompt: str) -> LLMResponse:
        payload = {"model": self.model_id, "temperature": self.temperature,
                   "max_tokens": self.max_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        last = "unknown error"
        for attempt in range(MAX_ATTEMPTS):
            try:
                r = await self._client.post("/chat/completions", json=payload)
            except httpx.RequestError as exc:
                # RequestError, not just TransportError: DecodingError (corrupt gzip
                # body) etc. must retry -> ModelError -> per-row '__error__', never
                # abort the whole run and discard completed rows.
                last = f"request error: {exc}"
            else:
                if r.status_code not in RETRY_STATUS:
                    if r.status_code >= 400:
                        # Non-retryable 4xx = auth/config problem; must not hide in rows.
                        raise ModelError(f"LLM HTTP {r.status_code}: {r.text[:200]}")
                    try:
                        data = r.json()
                        text = data["choices"][0]["message"]["content"] or ""
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        raise ModelError(f"unexpected LLM response shape: {exc}") from exc
                    usage = data.get("usage") or {}
                    return LLMResponse(text.strip(), usage.get("total_tokens"),
                                       {"usage": usage, "model": data.get("model")})
                last = f"HTTP {r.status_code}"
            if attempt < MAX_ATTEMPTS - 1:
                await asyncio.sleep(0.5 * (2 ** attempt) + random.uniform(0, 0.25))
        raise ModelError(f"LLM call failed after {MAX_ATTEMPTS} attempts ({last})")

    async def aclose(self) -> None:
        await self._client.aclose()
