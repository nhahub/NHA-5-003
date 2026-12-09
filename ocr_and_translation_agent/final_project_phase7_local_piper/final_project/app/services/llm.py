from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Protocol

from app.core.config import Settings
from app.core.errors import ConfigurationError, ExternalServiceError

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    finish_reason: Optional[str] = None


class LLMClient(Protocol):
    def complete(self, *, system: str, user: str, model: str, max_tokens: int,
                 temperature: float = 0.0) -> LLMResponse: ...


class GroqLLMClient:
    def __init__(self, api_key: str, timeout_s: float) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._client = None

    def complete(self, *, system: str, user: str, model: str, max_tokens: int,
                 temperature: float = 0.0) -> LLMResponse:
        try:
            if self._client is None:
                from groq import Groq

                self._client = Groq(api_key=self._api_key, timeout=self._timeout_s)
            response = self._client.chat.completions.create(
                model=model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            choice = response.choices[0]
            return LLMResponse((choice.message.content or "").strip(), choice.finish_reason)
        except Exception as exc:  # never leak details (or the key) to callers
            logger.warning("LLM call failed: %s", type(exc).__name__)
            raise ExternalServiceError(f"llm:{type(exc).__name__}", code="llm_unavailable") from exc


def make_llm_client(settings: Settings) -> GroqLLMClient:
    if not settings.groq_api_key:
        raise ConfigurationError("GROQ_API_KEY not set")
    return GroqLLMClient(settings.groq_api_key, settings.llm_timeout_s)
