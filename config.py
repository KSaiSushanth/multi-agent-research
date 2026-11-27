"""Central configuration for the Multi-Agent Research System.

All tunable values live here (or in the environment) so that the rest of the
codebase never hard-codes model names, limits or timeouts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load .env from the project root (does not override real env vars).
load_dotenv()

# CrewAI phones home by default; disable telemetry to keep runs fast/quiet.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings, resolved from environment variables."""

    # --- LLM (Groq by default; optional Gemini switch) -------------------
    # Groq remains the default to match the project specification. Set
    # LLM_PROVIDER=gemini and GEMINI_API_KEY=... to use Gemini instead.
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower()
    )
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip())
    gemini_backup_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            os.getenv(f"GEMINI_API_KEY_{i}", "").strip() for i in range(2, 6)
        )
    )
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.2))
    max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 3072))
    request_timeout: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT", 90))
    # gpt-oss models are reasoning models; "low" keeps latency down without hurting quality.
    reasoning_effort: str = field(
        default_factory=lambda: os.getenv("LLM_REASONING_EFFORT", "low").strip().lower()
    )

    # --- Retrieval -------------------------------------------------------
    max_queries: int = field(default_factory=lambda: _env_int("MAX_QUERIES", 6))
    results_per_query: int = field(default_factory=lambda: _env_int("RESULTS_PER_QUERY", 6))
    max_sources: int = field(default_factory=lambda: _env_int("MAX_SOURCES", 8))
    fetch_timeout: int = field(default_factory=lambda: _env_int("FETCH_TIMEOUT", 12))
    fetch_workers: int = field(default_factory=lambda: _env_int("FETCH_WORKERS", 8))
    search_workers: int = field(default_factory=lambda: _env_int("SEARCH_WORKERS", 6))
    max_content_chars: int = field(default_factory=lambda: _env_int("MAX_CONTENT_CHARS", 6000))
    # ~1200 chars/source keeps the summarizer AND reviewer prompts inside
    # Groq's free-tier 8k tokens-per-minute budget (8 sources x 1200 chars).
    summarizer_source_chars: int = field(default_factory=lambda: _env_int("SUMMARIZER_SOURCE_CHARS", 1200))
    min_relevance: float = field(default_factory=lambda: _env_float("MIN_RELEVANCE", 0.05))

    # --- Workflow --------------------------------------------------------
    enable_revision: bool = field(
        default_factory=lambda: os.getenv("ENABLE_REVISION", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    max_revision_rounds: int = field(default_factory=lambda: _env_int("MAX_REVISION_ROUNDS", 1))

    @property
    def gemini_keys(self) -> tuple[str, ...]:
        """Primary + backup Gemini keys, in rotation order."""
        return tuple(k for k in (self.gemini_api_key, *self.gemini_backup_keys) if k)

    @property
    def uses_gemini(self) -> bool:
        return self.llm_provider in {"gemini", "google"}

    @property
    def api_key(self) -> str:
        return self.gemini_api_key if self.uses_gemini else self.groq_api_key

    @property
    def active_model(self) -> str:
        return self.gemini_model if self.uses_gemini else self.model

    @property
    def provider_label(self) -> str:
        return "Gemini" if self.uses_gemini else "Groq"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def litellm_model(self) -> str:
        """Model string understood by LiteLLM (used by CrewAI)."""
        if self.uses_gemini:
            return self.gemini_model if "/" in self.gemini_model else f"gemini/{self.gemini_model}"
        return self.model if self.model.startswith("groq/") else f"groq/{self.model}"


settings = Settings()
