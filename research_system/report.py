"""Final report assembly.

The Orchestrator writes sections 1-10. This module guarantees the parts that
must never be hallucinated:

* the References section is generated from the source registry,
* citations to unknown source IDs are removed,
* section headings and numbering are normalised,
* report metadata is appended.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from config import Settings
from .sharing_layer import InformationSharingLayer, Source

# Canonical sections in the order required by the specification.
SECTIONS: list[tuple[str, int]] = [
    ("Executive Summary", 2),
    ("Introduction", 3),
    ("Research Objectives", 4),
    ("Key Findings", 5),
    ("Benefits and Advantages", 6),
    ("Limitations and Challenges", 7),
    ("Comparative Analysis", 8),
    ("Critical Analysis", 9),
    ("Conclusion", 10),
]
_SECTION_NUMBER = dict(SECTIONS)

_ALIASES: dict[str, str] = {
    "executive summary": "Executive Summary",
    "summary": "Executive Summary",
    "abstract": "Executive Summary",
    "introduction": "Introduction",
    "background": "Introduction",
    "research objectives": "Research Objectives",
    "objectives": "Research Objectives",
    "research questions": "Research Objectives",
    "key findings": "Key Findings",
    "findings": "Key Findings",
    "main findings": "Key Findings",
    "benefits and advantages": "Benefits and Advantages",
    "benefits": "Benefits and Advantages",
    "advantages": "Benefits and Advantages",
    "limitations and challenges": "Limitations and Challenges",
    "limitations": "Limitations and Challenges",
    "challenges": "Limitations and Challenges",
    "comparative analysis": "Comparative Analysis",
    "comparison": "Comparative Analysis",
    "comparisons": "Comparative Analysis",
    "critical analysis": "Critical Analysis",
    "discussion": "Critical Analysis",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
}

_HEADING_RE = re.compile(r"^(#{1,4})\s*(?:(\d+)\s*[.)]\s*)?(.+?)\s*#*\s*$", re.MULTILINE)
_CITATION_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_REFERENCES_RE = re.compile(
    r"\n\s*#{1,4}\s*(?:\d+\s*[.)]\s*)?(?:references|bibliography|works cited)\b.*\Z",
    re.IGNORECASE | re.DOTALL,
)

# Models sometimes leave "editing notes" instead of deleting a claim.
_PLACEHOLDER_RE = re.compile(
    r"\s*[\(\[](?:(?:unverified|unverifiable|unsupported)\s+)?(?:claim|statement|point)?\s*"
    r"(?:removed|deleted|omitted|excluded)[\)\]]",
    re.IGNORECASE,
)


def slugify(text: str, fallback: str = "research_report") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:60] or fallback


def strip_references(markdown: str) -> str:
    """Remove any References/Bibliography section the model may have written."""
    cleaned = _REFERENCES_RE.sub("", markdown)
    # Also handle a bold "**References**" pseudo-heading at the end.
    cleaned = re.sub(
        r"\n\s*\*\*(?:references|bibliography|works cited)\*\*.*\Z",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return cleaned.rstrip()


def normalize_headings(markdown: str) -> str:
    """Force the required section headings and numbering."""

    def _replace(match: re.Match[str]) -> str:
        title = re.sub(r"\s+", " ", match.group(3)).strip().rstrip(":").strip()
        canonical = _ALIASES.get(title.lower())
        if not canonical:
            return match.group(0)
        return f"## {_SECTION_NUMBER[canonical]}. {canonical}"

    return _HEADING_RE.sub(_replace, markdown)


_PAREN_CITATION_RE = re.compile(
    r"\(\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*(snippet[^)]{0,30})?\s*\)", re.IGNORECASE
)
_BARE_ID_RE = re.compile(r"(?<!\[)\b(S\d+)\b(?!\])")
_ADJACENT_CITATIONS_RE = re.compile(r"(?:\[S\d+\]\s*){2,}")
_NESTED_CITATION_RE = re.compile(r"\[([^\[\]]*\[S\d+\][^\[\]]*)\]")


def normalize_citation_styles(markdown: str) -> str:
    """Convert ``(S1)``, ``per S1`` and bare ``S1`` into canonical ``[S1]``."""

    def _paren(match: re.Match[str]) -> str:
        ids = re.findall(r"S\d+", match.group(1))
        suffix = " (snippet-level evidence)" if match.group(2) else ""
        return "".join(f"[{sid}]" for sid in ids) + suffix

    def _nested(match: re.Match[str]) -> str:
        inner = match.group(1)
        ids = list(dict.fromkeys(re.findall(r"S\d+", inner)))
        suffix = " (snippet-level evidence)" if "snippet-level evidence" in inner.lower() else ""
        return ", ".join(f"[{sid}]" for sid in ids) + suffix

    cleaned = _NESTED_CITATION_RE.sub(_nested, markdown)
    cleaned = _PAREN_CITATION_RE.sub(_paren, cleaned)
    cleaned = re.sub(r"\bper\s+(S\d+)\b", r"[\1]", cleaned, flags=re.IGNORECASE)
    cleaned = _BARE_ID_RE.sub(r"[\1]", cleaned)

    def _dedupe(match: re.Match[str]) -> str:
        ids = list(dict.fromkeys(re.findall(r"S\d+", match.group(0))))
        trailing = re.search(r"\s*$", match.group(0)).group(0)
        return "".join(f"[{sid}]" for sid in ids) + trailing

    return _ADJACENT_CITATIONS_RE.sub(_dedupe, cleaned)


def sanitize_citations(markdown: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Drop citations to source IDs that are not in the registry."""
    removed: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ids = re.findall(r"S\d+", match.group(1))
        keep = [sid for sid in ids if sid in valid_ids]
        removed.extend(sid for sid in ids if sid not in valid_ids)
        return "".join(f"[{sid}]" for sid in keep)

    cleaned = _CITATION_RE.sub(_replace, markdown)
    return cleaned, sorted(set(removed), key=lambda s: int(re.sub(r"\D", "", s) or 0))


def ensure_title(markdown: str, fallback_title: str) -> tuple[str, str]:
    """Guarantee exactly one H1 title and return (markdown, title)."""
    match = re.search(r"^#\s+(.+?)\s*$", markdown, flags=re.MULTILINE)
    if match:
        title = match.group(1).strip().strip("#").strip()
        # Remove duplicate H1 headings (models sometimes emit several).
        body = markdown[match.end() :]
        body = re.sub(r"^#\s+.+?\s*$", "", body, flags=re.MULTILINE)
        return f"# {title}\n{body.lstrip()}", title or fallback_title
    return f"# {fallback_title}\n\n{markdown.lstrip()}", fallback_title


def build_references(layer: InformationSharingLayer, cited_ids: list[str]) -> list[Source]:
    """Sources cited in the report, or every retrieved source as a fallback."""
    if cited_ids:
        return layer.sources_by_id(cited_ids)
    return layer.all_sources()


def references_markdown(sources: list[Source]) -> str:
    if not sources:
        return "## 11. References\n\n_No verifiable sources were retrieved for this report._\n"
    lines = ["## 11. References", ""]
    for source in sources:
        lines.append(source.reference_markdown())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _footer(layer: InformationSharingLayer, settings: Settings, runtime: float) -> str:
    total = len(layer.all_sources())
    full_text = sum(1 for s in layer.all_sources() if s.has_full_text)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    verdict = layer.review.get("verdict", "n/a")
    revision = " · one revision round applied" if layer.revision_applied else ""
    return (
        "\n---\n\n"
        f"*Generated {generated} · Model: `{settings.active_model}` via {settings.provider_label} · "
        f"Sources analysed: {total} ({full_text} full text, {total - full_text} snippet-only) · "
        f"Review verdict: {verdict}{revision} · Runtime: {runtime:.0f}s*\n"
    )


def strip_placeholders(markdown: str) -> str:
    """Remove leftover model editing notes such as "(unverified claim removed)"."""
    lines: list[str] = []
    for line in markdown.splitlines():
        if _PLACEHOLDER_RE.search(line):
            cleaned = _PLACEHOLDER_RE.sub("", line).rstrip()
            # Drop the whole bullet if only a label (or nothing) remains.
            if re.match(r"^\s*[-*]\s*(\*\*[^*]+\*\*:?)?\s*$", cleaned):
                continue
            line = cleaned
        lines.append(line)
    return "\n".join(lines)


def _citation_coverage(markdown: str) -> float:
    """Share of bullet points that carry at least one [S#] citation."""
    bullets = [
        line
        for line in markdown.splitlines()
        if re.match(r"^\s*[-*]\s+\S", line) and len(line.strip()) > 25
    ]
    if not bullets:
        return 1.0
    cited = sum(1 for line in bullets if re.search(r"\[S\d+\]", line))
    return cited / len(bullets)


def finalize_report(
    layer: InformationSharingLayer,
    raw_markdown: str,
    settings: Settings,
    runtime: float,
) -> dict[str, Any]:
    """Turn the Orchestrator's draft into the final, verified report."""
    valid_ids = set(layer.sources)
    body = strip_references(raw_markdown or "")
    body = normalize_headings(body)
    body = strip_placeholders(body)
    body = normalize_citation_styles(body)
    body, removed = sanitize_citations(body, valid_ids)

    fallback_title = layer.plan.get("title_hint") or f"Research Report: {layer.topic}"
    body, title = ensure_title(body, fallback_title)

    cited_ids = [sid for sid in layer.used_source_ids() if sid in valid_ids]
    # used_source_ids() also counts the summary; keep only IDs cited in the body.
    cited_in_body = sorted(
        {m.group(0) for m in re.finditer(r"\bS\d+\b", body)} & valid_ids,
        key=lambda s: int(re.sub(r"\D", "", s) or 0),
    )
    references = build_references(layer, cited_in_body)

    coverage = _citation_coverage(body)
    if coverage < 0.6:
        layer.warn(
            f"Low citation coverage: only {coverage:.0%} of bullet points in the report carry a source citation."
        )

    markdown = (
        body.rstrip()
        + "\n\n"
        + references_markdown(references)
        + _footer(layer, settings, runtime)
    )

    if removed:
        layer.warn(
            "Removed citations to source IDs that were not retrieved: "
            + ", ".join(f"[{sid}]" for sid in removed)
        )

    uncited = [s.id for s in layer.all_sources() if s.id not in cited_in_body]
    if uncited:
        layer.warn(
            "Retrieved but not cited in the final report: " + ", ".join(uncited)
        )

    layer.report = {
        "title": title,
        "markdown": markdown,
        "references": [s.to_dict() for s in references],
        "cited_source_ids": cited_in_body,
        "summary_cited_ids": cited_ids,
        "removed_citations": removed,
        "citation_coverage": round(coverage, 2),
        "word_count": len(re.findall(r"\b\w+\b", markdown)),
        "runtime_seconds": round(runtime, 1),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": settings.active_model,
    }
    return layer.report


def build_json_report(layer: InformationSharingLayer, settings: Settings) -> dict[str, Any]:
    """Full machine-readable export (report + every intermediate artefact)."""
    return {
        "meta": {
            "topic": layer.topic,
            "title": layer.report.get("title", ""),
            "generated_at": layer.report.get("generated_at", ""),
            "model": settings.active_model,
            "provider": settings.llm_provider,
            "runtime_seconds": layer.report.get("runtime_seconds", 0),
            "source_count": len(layer.all_sources()),
            "full_text_sources": sum(1 for s in layer.all_sources() if s.has_full_text),
            "review_verdict": layer.review.get("verdict", ""),
            "review_confidence": layer.review.get("confidence", ""),
            "citation_coverage": layer.report.get("citation_coverage", 0),
            "revision_applied": layer.revision_applied,
            "stage_timings": layer.timings,
        },
        "report": {
            "title": layer.report.get("title", ""),
            "markdown": layer.report.get("markdown", ""),
            "cited_source_ids": layer.report.get("cited_source_ids", []),
            "references": layer.report.get("references", []),
        },
        "plan": layer.plan,
        "retrieval": layer.retrieval_note,
        "sources": [s.to_dict() for s in layer.all_sources()],
        "summary": layer.summary,
        "review": layer.review,
        "warnings": layer.warnings,
        "events": layer.events,
    }


def build_json_text(layer: InformationSharingLayer, settings: Settings) -> str:
    return json.dumps(build_json_report(layer, settings), indent=2, ensure_ascii=False, default=str)
