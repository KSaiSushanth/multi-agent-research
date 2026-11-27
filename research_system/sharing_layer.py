"""Information-Sharing Layer.

This is *not* an agent. It is the shared, structured communication bus used by
all four agents to exchange instructions, sources, summaries and review
feedback while keeping a single source registry (S1, S2, S3, ...) consistent
from retrieval all the way to the final report.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .json_utils import truncate

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "ref_src",
    "mc_cid",
    "mc_eid",
}


def normalize_url(url: str) -> str:
    """Canonical form used for de-duplication (not for display)."""
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return url.strip().lower()
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    query = urlencode(
        [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS]
    )
    path = parts.path.rstrip("/") or "/"
    return urlunparse(("https", netloc, path, "", query, ""))


def normalize_doi(doi: str) -> str:
    doi = (doi or "").strip().lower()
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi)
    return doi


@dataclass
class Source:
    """A single retrieved research source with verifiable metadata."""

    id: str
    url: str
    title: str
    snippet: str = ""
    content: str = ""
    content_status: str = "snippet_only"  # "full_text" | "snippet_only"
    authors: str = ""
    year: str = ""
    venue: str = ""
    doi: str = ""
    domain: str = ""
    credibility: float = 0.0
    relevance: float = 0.0
    score: float = 0.0
    queries: list[str] = field(default_factory=list)

    @property
    def has_full_text(self) -> bool:
        return self.content_status == "full_text" and len(self.content) >= 200

    @property
    def evidence(self) -> str:
        """Best available evidence text for this source."""
        return self.content if self.has_full_text else (self.snippet or self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "authors": self.authors,
            "year": self.year,
            "venue": self.venue,
            "doi": self.doi,
            "domain": self.domain,
            "content_status": self.content_status,
            "snippet": self.snippet,
            "content": self.content,
            "credibility": round(self.credibility, 3),
            "relevance": round(self.relevance, 3),
            "score": round(self.score, 3),
            "queries": list(self.queries),
        }

    def metadata_line(self) -> str:
        bits = [f"[{self.id}] {self.title}"]
        if self.year:
            bits.append(f"({self.year})")
        if self.authors:
            bits.append(f"— {truncate(self.authors, 120)}")
        if self.venue:
            bits.append(f"— {truncate(self.venue, 100)}")
        bits.append(f"— {self.domain or urlparse(self.url).netloc}")
        if self.doi:
            bits.append(f"— DOI: {self.doi}")
        return " ".join(bits)

    def reference_markdown(self) -> str:
        """Markdown reference entry built only from verified metadata."""
        parts: list[str] = [f"**[{self.id}]** {self.title}."]
        if self.authors:
            parts.append(f"{self.authors}.")
        if self.year:
            parts.append(f"({self.year}).")
        if self.venue:
            parts.append(f"*{self.venue}*.")
        if self.doi:
            parts.append(f"DOI: [{self.doi}](https://doi.org/{self.doi}).")
        if self.url:
            parts.append(f"[{self.url}]({self.url})")
        if not self.has_full_text:
            parts.append("*(snippet only — full text not retrieved)*")
        return " ".join(parts)


class InformationSharingLayer:
    """Shared state + source registry + event log for the agent pipeline."""

    def __init__(self, on_event: Callable[[dict], None] | None = None) -> None:
        self.topic: str = ""
        self.plan: dict[str, Any] = {}
        self.sources: dict[str, Source] = {}
        self.retrieval_note: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}
        self.review: dict[str, Any] = {}
        self.revision_applied: bool = False
        self.report: dict[str, Any] = {}
        self.warnings: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.timings: dict[str, float] = {}
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        self._on_event = on_event
        self._url_index: dict[str, str] = {}
        self._doi_index: dict[str, str] = {}
        self._counter = 0
        self._stage_timers: dict[str, float] = {}

    # ------------------------------------------------------------------ events
    def emit(self, stage: str, status: str, message: str) -> None:
        """Record a workflow event and forward it to the UI callback."""
        event = {
            "stage": stage,
            "status": status,  # "running" | "done" | "warning" | "error"
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.events.append(event)
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:  # UI failures must never break the pipeline
                pass

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        self.emit("system", "warning", message)

    # ------------------------------------------------------------------ timing
    def start_stage(self, stage: str) -> None:
        self._stage_timers[stage] = time.perf_counter()

    def end_stage(self, stage: str) -> float:
        started = self._stage_timers.pop(stage, None)
        elapsed = round(time.perf_counter() - started, 2) if started else 0.0
        # A stage can run twice (revision round); keep the total, not the last run.
        self.timings[stage] = round(self.timings.get(stage, 0.0) + elapsed, 2)
        return elapsed

    # ---------------------------------------------------------------- registry
    def _next_id(self) -> str:
        self._counter += 1
        return f"S{self._counter}"

    def register_source(self, candidate: dict[str, Any]) -> Source:
        """Add a source, de-duplicating by URL/DOI. Existing IDs are preserved."""
        url = (candidate.get("url") or "").strip()
        doi = normalize_doi(candidate.get("doi", ""))
        url_key = normalize_url(url) if url else ""

        existing_id = self._url_index.get(url_key) if url_key else None
        if not existing_id and doi:
            existing_id = self._doi_index.get(doi)
        if existing_id:
            self._merge(self.sources[existing_id], candidate)
            return self.sources[existing_id]

        source = Source(
            id=self._next_id(),
            url=url,
            title=(candidate.get("title") or url or "Untitled source").strip(),
            snippet=(candidate.get("snippet") or "").strip(),
            content=(candidate.get("content") or "").strip(),
            content_status=candidate.get("content_status") or "snippet_only",
            authors=(candidate.get("authors") or "").strip(),
            year=str(candidate.get("year") or "").strip(),
            venue=(candidate.get("venue") or "").strip(),
            doi=doi,
            domain=(candidate.get("domain") or urlparse(url).netloc.lower().replace("www.", "")).strip(),
            credibility=float(candidate.get("credibility") or 0.0),
            relevance=float(candidate.get("relevance") or 0.0),
            score=float(candidate.get("score") or 0.0),
            queries=list(candidate.get("queries") or []),
        )
        self.sources[source.id] = source
        if url_key:
            self._url_index[url_key] = source.id
        if doi:
            self._doi_index[doi] = source.id
        return source

    def register_many(self, candidates: list[dict[str, Any]]) -> list[Source]:
        return [self.register_source(c) for c in candidates if (c.get("url") or "").strip()]

    def _merge(self, existing: Source, candidate: dict[str, Any]) -> None:
        """Enrich an existing source without ever overwriting verified data with blanks."""
        for attr in ("title", "authors", "year", "venue", "doi", "snippet"):
            if not getattr(existing, attr) and candidate.get(attr):
                setattr(existing, attr, str(candidate[attr]).strip())
        new_content = (candidate.get("content") or "").strip()
        if len(new_content) > len(existing.content):
            existing.content = new_content
        if candidate.get("content_status") == "full_text" and len(existing.content) >= 200:
            existing.content_status = "full_text"
        existing.credibility = max(existing.credibility, float(candidate.get("credibility") or 0.0))
        existing.relevance = max(existing.relevance, float(candidate.get("relevance") or 0.0))
        existing.score = max(existing.score, float(candidate.get("score") or 0.0))
        for query in candidate.get("queries") or []:
            if query not in existing.queries:
                existing.queries.append(query)

    def get_source(self, source_id: str) -> Source | None:
        return self.sources.get(source_id)

    def has_source(self, source_id: str) -> bool:
        return source_id in self.sources

    def all_sources(self) -> list[Source]:
        return list(self.sources.values())

    def sources_by_id(self, ids: list[str] | None = None) -> list[Source]:
        if not ids:
            return self.all_sources()
        return [self.sources[i] for i in ids if i in self.sources]

    def used_source_ids(self) -> list[str]:
        """Every source ID that actually appears in the summary or the report."""
        text = json.dumps(self.summary, ensure_ascii=False) + "\n" + self.report.get("markdown", "")
        found = {m.group(0) for m in re.finditer(r"\bS\d+\b", text)}
        ordered = sorted(found, key=lambda s: int(re.sub(r"\D", "", s) or 0))
        return [s for s in ordered if s in self.sources]

    # ------------------------------------------------------------ prompt views
    def sources_for_summary(self, per_source_chars: int = 1800) -> str:
        blocks: list[str] = []
        for source in self.all_sources():
            header = source.metadata_line()
            if source.has_full_text:
                body = truncate(source.content, per_source_chars)
                label = "FULL TEXT"
                # A page's extracted text can miss the part the search snippet
                # captured (e.g. JS-heavy pages); keep it when it adds evidence.
                extra = ""
                if source.snippet and source.snippet[:60].lower() not in source.content.lower():
                    extra = f"\nSearch snippet (verbatim): {truncate(source.snippet, 400)}"
            else:
                body = truncate(source.snippet or source.content, per_source_chars)
                label = "SNIPPET ONLY"
                extra = ""
            if not body:
                continue
            blocks.append(f"{header} [{label}]\n{body}{extra}")
        return "\n\n".join(blocks)

    def source_metadata_for_review(self, per_source_chars: int = 1600) -> str:
        """Evidence for the reviewer: the same window the summarizer saw."""
        lines: list[str] = []
        for source in self.all_sources():
            label = "full text" if source.has_full_text else "snippet only"
            if source.has_full_text:
                excerpt = truncate(source.content, per_source_chars)
                if source.snippet and source.snippet[:60].lower() not in source.content.lower():
                    excerpt += f"\n  Search snippet: {truncate(source.snippet, 600)}"
            else:
                excerpt = truncate(source.snippet or source.content, 700)
            lines.append(f"{source.metadata_line()} [{label}]\n  Evidence: {excerpt}")
        return "\n".join(lines)

    def reference_ids_for_report(self) -> str:
        return "\n".join(
            f"[{s.id}] {s.title} ({s.year or 'n.d.'}) — {s.domain}"
            + ("" if s.has_full_text else " [snippet only]")
            for s in self.all_sources()
        )

    # -------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "created_at": self.created_at,
            "plan": self.plan,
            "retrieval_note": self.retrieval_note,
            "sources": [s.to_dict() for s in self.all_sources()],
            "summary": self.summary,
            "review": self.review,
            "revision_applied": self.revision_applied,
            "report": self.report,
            "warnings": self.warnings,
            "timings": self.timings,
            "events": self.events,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)
