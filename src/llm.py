"""Model Router and Token & Cost Tracker for Migration Agent."""

import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from pydantic import BaseModel
import requests

from src.state import AgentState

# Default model identifiers on OpenRouter / Providers
FLASH_MODEL = os.getenv("MIGRATION_FLASH_MODEL", "google/gemini-2.5-flash")
PRO_MODEL = os.getenv("MIGRATION_PRO_MODEL", "google/gemini-2.5-pro")

# Token cost estimates ($ per 1M tokens) fallback if not reported by API
PRICING = {
    FLASH_MODEL: {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
    PRO_MODEL: {"input": 1.25 / 1_000_000, "output": 5.00 / 1_000_000},
}


def _retry_after_seconds(value: str) -> float | None:
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


class LLMResponse(BaseModel):
    content: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    model: str


class LLMRouter:
    """Manages LLM invocations, model escalation, and cost tracking."""

    def __init__(self, api_key: str | None = None, base_url: str = "https://openrouter.ai/api/v1"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url

    def complete(
        self,
        prompt: str,
        model_tier: Literal["flash", "pro"] = "flash",
        system_prompt: str | None = None,
        json_mode: bool = False,
        max_tokens: int = 4000,
        temperature: float = 0.0,
        max_retries: int = 3,
    ) -> LLMResponse:
        """Execute a completion using Flash or Pro model with retry logic."""
        if not self.api_key:
            raise ValueError("No API key configured for LLM. Please set OPENROUTER_API_KEY.")

        model = PRO_MODEL if model_tier == "pro" else FLASH_MODEL

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "usage": {"include": True},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/api-migration-agent",
            "X-Title": "Hybrid API Migration Agent",
        }

        last_err = None
        attempts = 0
        for attempt in range(max_retries):
            attempts = attempt + 1
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    content = choice["message"]["content"] or ""
                    usage = data.get("usage", {})
                    tokens_in = usage.get("prompt_tokens", 0)
                    tokens_out = usage.get("completion_tokens", 0)

                    cost = usage.get("cost")
                    if cost is None:
                        rates = PRICING.get(model, PRICING[FLASH_MODEL])
                        cost = (tokens_in * rates["input"]) + (tokens_out * rates["output"])

                    return LLMResponse(
                        content=content.strip(),
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_usd=float(cost),
                        model=model,
                    )
                else:
                    last_err = f"HTTP {resp.status_code}: {resp.text}"
                    if resp.status_code in (400, 401, 403, 404):
                        break
                    delay = 2 ** attempt
                    if resp.status_code == 429:
                        retry_after = _retry_after_seconds(resp.headers.get("Retry-After", ""))
                        if retry_after is not None:
                            delay = retry_after
                    if attempt < max_retries - 1:
                        time.sleep(delay)
            except Exception as e:
                last_err = str(e)
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"LLM request failed after {attempts} attempts: {last_err}")

    def track(self, state: AgentState, resp: LLMResponse) -> None:
        """Update AgentState token usage and costs."""
        state.total_tokens_in += resp.tokens_in
        state.total_tokens_out += resp.tokens_out
        state.total_cost_usd += resp.cost_usd
