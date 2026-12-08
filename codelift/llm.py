"""Model Router, Deterministic Disk Cache, and Token & Cost Tracker."""

import hashlib
import json
import logging
import os
from pathlib import Path
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from urllib.parse import urlsplit
from pydantic import BaseModel
import requests

from codelift.state import AgentState

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_BASE_URL = "https://api.openai.com/v1"

# Default model identifiers per provider
FLASH_MODEL = os.getenv("MIGRATION_FLASH_MODEL", "google/gemini-2.5-flash")
PRO_MODEL = os.getenv("MIGRATION_PRO_MODEL", "google/gemini-2.5-pro")
GEMINI_FLASH_MODEL = "gemini-3-flash-preview"
GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
OPENAI_FLASH_MODEL = "gpt-4o-mini"
OPENAI_PRO_MODEL = "gpt-4o"
GEMINI_FALLBACK_MODELS = [
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]

# Token cost estimates ($ per 1M tokens) fallback if not reported by API
PRICING = {
    FLASH_MODEL: {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
    PRO_MODEL: {"input": 1.25 / 1_000_000, "output": 5.00 / 1_000_000},
    GEMINI_FLASH_MODEL: {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
    GEMINI_PRO_MODEL: {"input": 1.25 / 1_000_000, "output": 5.00 / 1_000_000},
    OPENAI_FLASH_MODEL: {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    OPENAI_PRO_MODEL: {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
    "flash_default": {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
    "pro_default": {"input": 1.25 / 1_000_000, "output": 5.00 / 1_000_000},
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


logger = logging.getLogger(__name__)


def _url_has_host(url: str, host: str) -> bool:
    try:
        return urlsplit(url).hostname == host
    except ValueError:
        return False


def _load_dotenv_if_present() -> None:
    """Load KEY=VALUE pairs from local .env files without overwriting existing env vars."""
    candidates = [
        Path(__file__).resolve().parent.parent / ".env",
        Path.cwd() / ".env",
    ]
    seen: set[Path] = set()
    for env_path in candidates:
        try:
            resolved = env_path.resolve()
        except Exception:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw_line in resolved.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except Exception:
            logger.warning("Could not read .env file", exc_info=True)


class LLMResponse(BaseModel):
    content: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    model: str
    cached: bool = False


class LLMRouter:
    """Manages LLM invocations, deterministic disk cache, model escalation, and cost tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        use_cache: bool = True,
        cache_path: Path | str = ".agent_cache/llm_cache.json",
    ):
        self.provider: Literal["openrouter", "gemini", "openai"]
        if api_key is None:
            _load_dotenv_if_present()
            gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            openrouter_key = os.getenv("OPENROUTER_API_KEY")
            openai_key = os.getenv("OPENAI_API_KEY")
            if gemini_key:
                self.api_key: str | None = gemini_key
                self.provider = "gemini"
                resolved_base = base_url or GEMINI_OPENAI_BASE_URL
            elif openrouter_key:
                self.api_key = openrouter_key
                self.provider = "openrouter"
                resolved_base = base_url or OPENROUTER_BASE_URL
            elif openai_key:
                self.api_key = openai_key
                if openai_key.startswith("sk-or-"):
                    self.provider = "openrouter"
                    resolved_base = base_url or OPENROUTER_BASE_URL
                elif openai_key.startswith(("AQ.", "AIza")):
                    self.provider = "gemini"
                    resolved_base = base_url or GEMINI_OPENAI_BASE_URL
                else:
                    self.provider = "openai"
                    resolved_base = base_url or OPENAI_BASE_URL
            else:
                self.api_key = None
                self.provider = "gemini"
                resolved_base = base_url or GEMINI_OPENAI_BASE_URL
        else:
            self.api_key = api_key
            if api_key.startswith("sk-or-"):
                self.provider = "openrouter"
                default_base = OPENROUTER_BASE_URL
            elif api_key.startswith(("AQ.", "AIza")):
                self.provider = "gemini"
                default_base = GEMINI_OPENAI_BASE_URL
            else:
                self.provider = "openai"
                default_base = OPENAI_BASE_URL
            resolved_base = base_url if base_url is not None else default_base

        if base_url is not None:
            if _url_has_host(resolved_base, "generativelanguage.googleapis.com"):
                self.provider = "gemini"
            elif _url_has_host(resolved_base, "openrouter.ai"):
                self.provider = "openrouter"
            elif _url_has_host(resolved_base, "api.openai.com"):
                self.provider = "openai"

        self.base_url = resolved_base.rstrip("/")
        self.use_cache = use_cache
        self.cache_path = Path(cache_path)
        self._cache: dict[str, dict[str, Any]] = self._load_cache() if self.use_cache else {}

    @property
    def is_gemini(self) -> bool:
        return self.provider == "gemini" or _url_has_host(
            self.base_url, "generativelanguage.googleapis.com"
        )

    def _resolve_model(self, model_tier: Literal["flash", "pro"]) -> str:
        if self.provider == "gemini":
            if model_tier == "pro":
                return os.getenv("MIGRATION_PRO_MODEL", GEMINI_PRO_MODEL)
            return os.getenv("MIGRATION_FLASH_MODEL", GEMINI_FLASH_MODEL)
        if self.provider == "openai":
            if model_tier == "pro":
                return os.getenv("MIGRATION_PRO_MODEL", OPENAI_PRO_MODEL)
            return os.getenv("MIGRATION_FLASH_MODEL", OPENAI_FLASH_MODEL)
        if model_tier == "pro":
            return os.getenv("MIGRATION_PRO_MODEL", PRO_MODEL)
        return os.getenv("MIGRATION_FLASH_MODEL", FLASH_MODEL)

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    @staticmethod
    def _make_cache_key(
        provider: str,
        resolved_model: str,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        system_prompt: str | None,
        prompt: str,
    ) -> str:
        raw = json.dumps(
            {
                "provider": provider,
                "model": resolved_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "system_prompt": system_prompt or "",
                "prompt": prompt,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{provider}:{resolved_model}:{digest}"

    def complete(
        self,
        prompt: str,
        model_tier: Literal["flash", "pro"] = "flash",
        system_prompt: str | None = None,
        json_mode: bool = False,
        max_tokens: int = 4000,
        temperature: float = 0.0,
        max_retries: int = 4,
    ) -> LLMResponse:
        """Execute a completion using Flash or Pro model with deterministic disk cache and retry logic."""
        resolved_model = self._resolve_model(model_tier)
        cache_key = self._make_cache_key(
            provider=self.provider,
            resolved_model=resolved_model,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
            system_prompt=system_prompt,
            prompt=prompt,
        )
        if self.use_cache and cache_key in self._cache:
            entry = self._cache[cache_key]
            return LLMResponse(
                content=entry["content"],
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                model=entry.get("model", resolved_model),
                cached=True,
            )

        if not self.api_key:
            raise ValueError(
                "No API key configured for LLM. Please set GEMINI_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY."
            )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        effective_max_tokens = max(max_tokens, 4096) if self.is_gemini else max_tokens
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
            "usage": {"include": True},
        }
        if self.is_gemini:
            # Keep thinking budget compact so output does not truncate on thinking tokens
            payload["reasoning_effort"] = "low"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter" or "openrouter.ai" in self.base_url:
            headers["HTTP-Referer"] = "https://github.com/api-migration-agent"
            headers["X-Title"] = "Hybrid API Migration Agent"

        fallback_queue = (
            [m for m in GEMINI_FALLBACK_MODELS if m != resolved_model]
            if self.is_gemini
            else []
        )
        attempts_total = max(max_retries, len(fallback_queue) + 2)

        last_err = None
        attempts = 0
        for attempt in range(attempts_total):
            attempts = attempt + 1
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
            except Exception as e:
                last_err = str(e)
                if attempt < attempts_total - 1:
                    time.sleep(1.5 if "SSL" in last_err else min(2 ** attempt, 8))
                continue

            if resp.status_code in (400, 401, 403) or (
                resp.status_code == 404 and not (self.is_gemini and fallback_queue)
            ):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

            if resp.status_code == 200:
                try:
                    data = resp.json()
                    choice = data["choices"][0]
                    content = choice["message"]["content"] or ""
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    tokens_in = int(usage.get("prompt_tokens") or 0)
                    tokens_out = int(usage.get("completion_tokens") or 0)
                except Exception as e:
                    last_err = str(e)
                    if attempt < attempts_total - 1:
                        time.sleep(min(2 ** attempt, 8))
                    continue

                actual_model = payload["model"]
                cost = usage.get("cost")
                if cost is None:
                    default_rate = (
                        PRICING["pro_default"] if model_tier == "pro" else PRICING["flash_default"]
                    )
                    rates = PRICING.get(actual_model, default_rate)
                    cost = (tokens_in * rates["input"]) + (tokens_out * rates["output"])

                stripped_content = content.strip()
                result = LLMResponse(
                    content=stripped_content,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=float(cost),
                    model=actual_model,
                    cached=False,
                )
                if (
                    self.use_cache
                    and bool(stripped_content)
                    and finish_reason != "length"
                    and actual_model == resolved_model
                ):
                    self._cache[cache_key] = {
                        "content": result.content,
                        "model": result.model,
                    }
                    self._save_cache()
                return result
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text}"
                # On Gemini, fall back across available models on quota/availability errors
                if self.is_gemini and resp.status_code in (404, 429, 503) and fallback_queue:
                    payload["model"] = fallback_queue.pop(0)
                    continue
                if attempt < attempts_total - 1:
                    delay = min(2 ** attempt, 8)
                    if resp.status_code == 429:
                        retry_after = _retry_after_seconds(resp.headers.get("Retry-After", ""))
                        if retry_after is not None:
                            delay = retry_after
                    time.sleep(delay)

        raise RuntimeError(f"LLM request failed after {attempts} attempts: {last_err}")

    def track(self, state: AgentState, resp: LLMResponse) -> None:
        """Update AgentState token usage and costs."""
        state.total_tokens_in += resp.tokens_in
        state.total_tokens_out += resp.tokens_out
        state.total_cost_usd += resp.cost_usd
