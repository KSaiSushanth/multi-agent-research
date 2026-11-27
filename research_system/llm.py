"""LLM configuration for CrewAI.

Groq is the default provider for all four agents, exposed to CrewAI through
LiteLLM as ``groq/<model>``. An optional ``LLM_PROVIDER=gemini`` switch routes
the same four agents through ``gemini/<model>`` for higher free-tier limits.
"""

from __future__ import annotations

from config import Settings, settings as default_settings

from crewai import LLM


class LLMConfigurationError(RuntimeError):
    """Raised when the Groq credentials are missing."""


def _configure_litellm() -> None:
    """Make LiteLLM tolerant of provider quirks (unsupported params, 429s)."""
    try:
        import litellm

        litellm.drop_params = True      # drop params Groq does not accept
        litellm.num_retries = 2         # retry transient rate limits / 5xx
        litellm.suppress_debug_info = True
    except Exception:  # noqa: BLE001 - optional hardening only
        pass


def build_llm(
    settings: Settings | None = None,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    api_key: str | None = None,
) -> LLM:
    """Create a CrewAI ``LLM`` bound to Groq."""
    cfg = settings or default_settings
    _configure_litellm()
    common: dict = {
        "model": cfg.litellm_model,
        "api_key": api_key or cfg.api_key,
        "temperature": cfg.temperature if temperature is None else temperature,
        "max_tokens": cfg.max_tokens if max_tokens is None else max_tokens,
        "timeout": cfg.request_timeout,
    }

    if cfg.uses_gemini:
        if not cfg.gemini_api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Add LLM_PROVIDER=gemini and GEMINI_API_KEY=... "
                "to .env (see .env.example) and restart the app."
            )
        # Gemini does not use gpt-oss reasoning_effort.
        return LLM(**common)

    if not cfg.groq_api_key:
        raise LLMConfigurationError(
            "GROQ_API_KEY is not set. Create a .env file with GROQ_API_KEY=... "
            "(see .env.example) and restart the app."
        )
    if cfg.reasoning_effort:
        common["reasoning_effort"] = cfg.reasoning_effort
    return LLM(**common)
