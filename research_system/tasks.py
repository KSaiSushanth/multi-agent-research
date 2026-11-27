"""CrewAI task definitions — one focused task per agent stage."""

from __future__ import annotations

import json

from config import Settings

from crewai import Agent, Task

from . import prompts
from .sharing_layer import InformationSharingLayer


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- (none)"


def _json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1)


def planning_task(agent: Agent, topic: str) -> Task:
    return Task(
        description=prompts.PLANNING.substitute(topic=topic),
        expected_output="A single JSON object with title_hint, objective, scope, sub_questions, queries and source_priorities.",
        agent=agent,
    )


def retrieval_task(agent: Agent, topic: str, plan: dict) -> Task:
    return Task(
        description=prompts.RETRIEVAL.substitute(
            topic=topic,
            objective=plan.get("objective", ""),
            queries=_bullets(plan.get("queries", [])),
        ),
        expected_output=(
            "The web_research tool call followed by a JSON object with coverage, gaps and notes."
        ),
        agent=agent,
    )


def summary_task(
    agent: Agent,
    topic: str,
    layer: InformationSharingLayer,
    settings: Settings,
    corrections: list[dict] | None = None,
) -> Task:
    sources = layer.sources_for_summary(settings.summarizer_source_chars)
    if corrections:
        description = prompts.REVISION.substitute(
            topic=topic,
            corrections=_bullets(
                [f"{c.get('issue') or 'Issue'}: {c.get('correction') or ''}".strip() for c in corrections]
            ),
            sources=sources,
        )
        expected = "Corrected JSON summary with the same schema, every claim cited with [S#]."
    else:
        description = prompts.SUMMARY.substitute(topic=topic, sources=sources)
        expected = (
            "A single JSON object with overview, themes, key_findings, observations, benefits, "
            "limitations, comparisons, evidence_gaps and source_ids_used."
        )
    return Task(description=description, expected_output=expected, agent=agent)


def review_task(
    agent: Agent,
    topic: str,
    summary: dict,
    layer: InformationSharingLayer,
    evidence_chars: int = 1600,
) -> Task:
    valid_ids = [source.id for source in layer.all_sources()]
    return Task(
        description=prompts.REVIEW.substitute(
            topic=topic,
            summary=_json(summary),
            valid_ids=", ".join(valid_ids),
            sources_meta=layer.source_metadata_for_review(evidence_chars),
        ),
        expected_output=(
            "A single JSON review object with strengths, unsupported_claims, contradictions, "
            "missing_information, citation_issues, corrections, overall_assessment, verdict and confidence."
        ),
        agent=agent,
    )


def report_task(
    agent: Agent,
    topic: str,
    plan: dict,
    summary: dict,
    review: dict,
    layer: InformationSharingLayer,
) -> Task:
    corrections = review.get("corrections", [])
    review_summary = (
        f"Verdict: {review.get('verdict', 'accept')} (confidence: {review.get('confidence', 'medium')}). "
        f"{review.get('overall_assessment', '')}"
    )
    if corrections:
        review_summary += "\nCorrections that must be reflected in the report:\n" + _bullets(
            [f"{c.get('issue') or 'Issue'}: {c.get('correction') or ''}".strip() for c in corrections]
        )
    if review.get("unsupported_claims"):
        review_summary += "\nClaims the review could not verify (do not present these as established facts):\n" + _bullets(
            [c.get("claim", "") for c in review["unsupported_claims"] if c.get("claim")]
        )
    if review.get("missing_information"):
        review_summary += "\nEvidence gaps the review noted (address these in the Critical Analysis):\n" + _bullets(
            review["missing_information"]
        )

    return Task(
        description=prompts.REPORT.substitute(
            topic=topic,
            objective=plan.get("objective", ""),
            sub_questions="; ".join(plan.get("sub_questions", [])) or "(none)",
            summary=_json(summary),
            review_summary=review_summary,
            refs=layer.reference_ids_for_report(),
        ),
        expected_output=(
            "A complete Markdown research report with an H1 title and sections 2-10, "
            "using only [S#] citations from the supplied registry."
        ),
        agent=agent,
    )
