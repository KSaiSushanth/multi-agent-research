"""CrewAI tools used by the Retrieval/Search Agent.

The tool performs the actual network I/O (DDGS search + page extraction) and
registers every source in the Information-Sharing Layer, returning a compact
JSON summary. The agent stays in control of *which* queries to run, while the
tool guarantees the retrieval is fast, concurrent and deterministic.
"""

from __future__ import annotations

import json
import re
from typing import Any, Type

from config import Settings

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from .search import build_candidates
from .sharing_layer import InformationSharingLayer


class WebResearchInput(BaseModel):
    """Arguments for the web research tool."""

    queries: str = Field(
        description=(
            "Search queries separated by new lines or semicolons. "
            "Use 4-8 specific, information-dense queries. No numbering, no quotes."
        )
    )
    results_per_query: int = Field(
        default=6,
        description="How many search results to consider per query (3-10).",
    )


def _parse_queries(raw: str) -> list[str]:
    parts = re.split(r"[\n;]+", raw or "")
    queries: list[str] = []
    for part in parts:
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", part).strip().strip("\"'")
        cleaned = re.sub(r"\s+", " ", cleaned)
        if len(cleaned) >= 4 and cleaned.lower() not in {q.lower() for q in queries}:
            queries.append(cleaned)
    return queries


class WebResearchTool(BaseTool):
    """Concurrent web search + article extraction with source registration."""

    name: str = "web_research"
    description: str = (
        "Search the web for credible research material on the given queries, extract the "
        "article text, and register every source with a stable ID (S1, S2, ...). "
        "Call this exactly once with all planned queries. Returns JSON describing the "
        "newly registered sources (IDs, titles, domains, evidence quality)."
    )
    args_schema: Type[BaseModel] = WebResearchInput

    # Injected dependencies (excluded from the tool schema).
    layer: Any = Field(default=None, exclude=True)
    settings: Any = Field(default=None, exclude=True)
    topic: str = Field(default="", exclude=True)

    def _run(self, queries: str, results_per_query: int = 6) -> str:  # noqa: D401
        layer: InformationSharingLayer = self.layer
        cfg: Settings = self.settings
        if layer is None or cfg is None:
            return json.dumps({"error": "Tool is not initialised."})

        parsed = _parse_queries(queries)[: cfg.max_queries + 2]
        if not parsed:
            return json.dumps({"error": "No usable queries were provided."})

        effective_cfg = cfg
        per_query = max(3, min(int(results_per_query or cfg.results_per_query), 10))
        if per_query != cfg.results_per_query:
            from dataclasses import replace

            effective_cfg = replace(cfg, results_per_query=per_query)

        candidates = build_candidates(
            topic=self.topic or layer.topic,
            queries=parsed,
            settings=effective_cfg,
            exclude_urls=[s.url for s in layer.all_sources()],
        )
        # Hard cap on the total registry size (keeps prompts small and fast).
        remaining = max(0, cfg.max_sources - len(layer.all_sources()))
        registered = layer.register_many(candidates[:remaining]) if remaining else []
        layer.emit(
            "retrieval",
            "running",
            f"Searched {len(parsed)} queries → {len(registered)} new sources registered.",
        )

        payload = {
            "queries_used": parsed,
            "new_sources": [
                {
                    "id": source.id,
                    "title": source.title,
                    "domain": source.domain,
                    "year": source.year,
                    "evidence": "full_text" if source.has_full_text else "snippet_only",
                }
                for source in registered
            ],
            "total_sources": len(layer.all_sources()),
        }
        return json.dumps(payload, ensure_ascii=False)
