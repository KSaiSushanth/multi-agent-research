"""Prompt templates for the four agents.

Templates use ``string.Template`` ($placeholders) so JSON braces in the
examples never need escaping. Every prompt is deliberately short: the models
are fast, and concise prompts reduce latency and drift.
"""

from __future__ import annotations

from string import Template

PLANNING = Template(
    """Research topic: $topic

You coordinate a multi-agent research system. Break the topic into a focused research plan.

Return ONLY a JSON object (no markdown, no commentary):
{
  "title_hint": "short professional report title",
  "objective": "one sentence describing what the research must establish",
  "scope": "what is in and out of scope",
  "sub_questions": ["3-5 specific questions the research must answer"],
  "queries": ["5-6 web search queries"],
  "source_priorities": ["preferred source types, e.g. peer-reviewed studies, government reports"]
}

Rules:
- Queries must be concrete search phrases (8-14 words) combining the topic with terms such as "study", "systematic review", "evidence", or a recent year.
- No site: operators, no quotation marks, no numbering.
- Do not answer the research question yet."""
)

RETRIEVAL = Template(
    """Research topic: $topic
Objective: $objective
Planned search queries:
$queries

Use the `web_research` tool exactly once with these queries. If a key sub-question is clearly uncovered, add up to 2 refined queries to the same call.

After the tool returns, reply with ONLY this JSON:
{
  "coverage": "1-2 sentences on how well the retrieved sources cover the topic",
  "gaps": ["important aspects the sources do not cover"],
  "notes": "any source-quality caveats"
}

Never invent sources, titles or URLs. Only describe what the tool returned."""
)

SUMMARY = Template(
    """Research topic: $topic

RETRIEVED SOURCES (each block starts with [S#] and its evidence type):
$sources

Analyse ONLY these sources and return ONLY a JSON object:
{
  "overview": "2-3 sentence synthesis",
  "themes": [{"theme": "theme name", "findings": [{"claim": "finding", "source_ids": ["S1"]}]}],
  "key_findings": [{"claim": "most important finding", "source_ids": ["S2"]}],
  "observations": ["pattern directly visible in the cited findings (no speculation)"],
  "benefits": [{"claim": "reported benefit", "source_ids": ["S1"]}],
  "limitations": [{"claim": "reported limitation, risk or challenge", "source_ids": ["S3"]}],
  "comparisons": [{"aspect": "aspect compared", "sources": ["S1", "S2"], "agreement": "agree", "note": "how they differ"}],
  "evidence_gaps": ["what the sources do not establish"],
  "source_ids_used": ["S1", "S2"]
}

Rules:
- EVERY finding, key finding, benefit and limitation is an object with a "claim" and a non-empty "source_ids" list. Never omit source_ids.
- source_ids must come from the supplied sources only. Never invent IDs, facts or metadata.
- FULL TEXT sources may support specific claims and numbers.
- SNIPPET ONLY sources: restate only what the snippet explicitly says. Do not infer findings from a title.
- If a snippet only repeats the title, authors or publication date, it contains no findings: do not use that source.
- Every theme MUST have at least one finding object.
- Use every source that provides usable evidence: aim for at least one finding per usable source.
- Do not repeat the same finding across fields.
- 3-5 themes, 5-8 key findings, concise bullets. "agreement" must be agree, disagree or mixed."""
)

REVISION = Template(
    """Research topic: $topic

The reviewer flagged these problems in the previous summary:
$corrections

RETRIEVED SOURCES:
$sources

Produce a corrected summary with exactly this JSON structure:
{
  "overview": "...",
  "themes": [{"theme": "...", "findings": [{"claim": "...", "source_ids": ["S1"]}]}],
  "key_findings": [{"claim": "...", "source_ids": ["S2"]}],
  "observations": ["..."],
  "benefits": [{"claim": "...", "source_ids": ["S1"]}],
  "limitations": [{"claim": "...", "source_ids": ["S3"]}],
  "comparisons": [{"aspect": "...", "sources": ["S1", "S2"], "agreement": "agree", "note": "..."}],
  "evidence_gaps": ["..."],
  "source_ids_used": ["S1", "S2"]
}

Rules:
- Fix every flagged issue. Remove or qualify any claim the sources do not support.
- Every finding, benefit and limitation needs a non-empty "source_ids" list from the supplied sources.
- Never invent sources, IDs, facts or metadata.
- Same length limits as before."""
)

REVIEW = Template(
    """Research topic: $topic

RESEARCH SUMMARY UNDER REVIEW:
$summary

SOURCE REGISTRY (the only valid source IDs are: $valid_ids):
$sources_meta

Audit the summary against the sources. Return ONLY JSON:
{
  "strengths": ["..."],
  "unsupported_claims": [{"claim": "...", "reason": "...", "source_ids": ["S1"]}],
  "contradictions": [{"issue": "...", "sources": ["S1", "S2"], "note": "..."}],
  "missing_information": ["..."],
  "citation_issues": ["..."],
  "corrections": [{"issue": "...", "correction": "..."}],
  "overall_assessment": "2-3 sentences",
  "verdict": "accept",
  "confidence": "medium"
}

Rules:
- Each source below shows its extracted text and/or its original search snippet. A claim is supported if either states it.
- Do not flag a claim merely because the excerpt is short. Flag it only when the evidence contradicts it or does not mention it at all.
- If a claim cannot be checked because the excerpt is too thin, list it under missing_information as "Unverifiable: <claim>" instead of unsupported_claims.
- Check that every [S#] exists in the registry and is used correctly.
- Use verdict "revise" only for material problems: unsupported claims, wrong citations, or contradictions presented as consensus.
- Do not create sources or evidence."""
)

REPORT = Template(
    """Research topic: $topic
Objective: $objective
Sub-questions: $sub_questions

VALIDATED SUMMARY (from the Summarizer, already reviewed):
$summary

REVIEW OUTCOME: $review_summary

SOURCES AVAILABLE FOR CITATION (use these IDs only):
$refs

Write the final research report in Markdown with exactly this structure:
# <report title>
## 2. Executive Summary
## 3. Introduction
## 4. Research Objectives
## 5. Key Findings
## 6. Benefits and Advantages
## 7. Limitations and Challenges
## 8. Comparative Analysis
## 9. Critical Analysis
## 10. Conclusion

Rules:
- Cite claims with [S1] style IDs. Never cite an ID outside the list above.
- The report must not introduce any fact, statistic or claim that is absent from the validated summary. You are restructuring and explaining the summary, not doing new research.
- Every bullet and every factual sentence must carry at least one [S#] citation. If the sources do not support a point, omit it silently — never write placeholders such as "(claim removed)".
- Cite only the source whose evidence in the summary actually contains the statement.
- Never invent titles, authors, years, journals, DOIs or URLs.
- Do not add a References section; it is generated automatically from the source registry.
- Do not include any claim the review listed as unverified or unsupported.
- When a claim rests on a source marked "snippet only", add "(snippet-level evidence)" after the citation.
- Present disagreements between sources honestly; never force consensus.
- 900-1200 words, professional academic tone. Tables are allowed in the Comparative Analysis section only."""
)
