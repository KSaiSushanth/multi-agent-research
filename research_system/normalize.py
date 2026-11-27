"""Normalisers that turn loosely-shaped LLM JSON into stable schemas.

Models occasionally return a string where a list is expected (or a dict where a
string is expected). The UI and the report generator should never crash because
of that, so every stage output is coerced here.
"""

from __future__ import annotations

import re
from typing import Any

from .json_utils import as_dict, as_list, as_text


def _str_list(value: Any, limit: int | None = None) -> list[str]:
    items = [as_text(item) for item in as_list(value)]
    items = [item for item in items if item]
    return items[:limit] if limit else items


_SOURCE_ID_RE = re.compile(r"^S\d+$")


def _cited_items(value: Any) -> list[str]:
    """Normalise a findings list to ``"claim [S1][S2]"`` strings.

    Accepts both structured objects (``{"claim": ..., "source_ids": [...]}``)
    and plain strings, so citations are rendered deterministically even if the
    model mixes the two shapes.
    """
    items: list[str] = []
    for item in as_list(value):
        if isinstance(item, dict):
            claim = as_text(item.get("claim") or item.get("finding") or item.get("text"))
            ids = [sid for sid in _str_list(item.get("source_ids") or item.get("sources")) if _SOURCE_ID_RE.match(sid)]
            if not claim:
                continue
            if ids and not re.search(r"\[S\d+\]", claim):
                claim = f"{claim.rstrip('.')} " + "".join(f"[{sid}]" for sid in ids)
            items.append(claim)
        else:
            text = as_text(item)
            if text:
                items.append(text)
    return items


def normalize_plan(raw: dict[str, Any], topic: str) -> dict[str, Any]:
    plan = as_dict(raw)
    queries = _str_list(plan.get("queries"), limit=10)
    if not queries:
        queries = [
            topic,
            f"{topic} systematic review",
            f"{topic} benefits and limitations",
            f"{topic} recent research findings",
        ]
    return {
        "title_hint": as_text(plan.get("title_hint")) or f"Research Report: {topic}",
        "objective": as_text(plan.get("objective")) or f"Analyse the current research on {topic}.",
        "scope": as_text(plan.get("scope")),
        "sub_questions": _str_list(plan.get("sub_questions"), limit=6),
        "queries": queries,
        "source_priorities": _str_list(plan.get("source_priorities"), limit=6),
    }


def normalize_retrieval_note(raw: dict[str, Any], source_count: int) -> dict[str, Any]:
    note = as_dict(raw)
    return {
        "coverage": as_text(note.get("coverage")),
        "gaps": _str_list(note.get("gaps"), limit=6),
        "notes": as_text(note.get("notes")),
        "source_count": source_count,
    }


def normalize_summary(raw: dict[str, Any]) -> dict[str, Any]:
    summary = as_dict(raw)
    key_findings = _cited_items(summary.get("key_findings") or summary.get("findings"))

    themes: list[dict[str, Any]] = []
    for item in as_list(summary.get("themes")):
        if isinstance(item, dict):
            theme = as_text(item.get("theme") or item.get("name") or item.get("title"))
            findings = _cited_items(item.get("findings") or item.get("points") or item.get("claims"))
        else:
            theme, findings = as_text(item), []
        if findings:  # never surface an empty theme heading
            themes.append({"theme": theme or "Recurring findings", "findings": findings})

    comparisons: list[dict[str, Any]] = []
    for item in as_list(summary.get("comparisons")):
        if not isinstance(item, dict):
            comparisons.append({"aspect": as_text(item), "sources": [], "agreement": "mixed", "note": ""})
            continue
        agreement = as_text(item.get("agreement")).lower()
        if agreement not in {"agree", "disagree", "mixed"}:
            agreement = "mixed"
        aspect = as_text(item.get("aspect") or item.get("topic"))
        note = as_text(item.get("note") or item.get("detail"))
        if not aspect and not note:
            continue
        comparisons.append(
            {
                "aspect": aspect,
                "sources": _str_list(item.get("sources") or item.get("source_ids")),
                "agreement": agreement,
                "note": note,
            }
        )

    return {
        "overview": as_text(summary.get("overview") or summary.get("summary")),
        "themes": themes,
        "key_findings": key_findings,
        # Observations without a source ID are speculation, not evidence.
        "observations": [
            item for item in _cited_items(summary.get("observations")) if re.search(r"\[S\d+\]", item)
        ],
        "benefits": _cited_items(summary.get("benefits") or summary.get("advantages")),
        "limitations": _cited_items(summary.get("limitations") or summary.get("challenges")),
        "comparisons": comparisons,
        "evidence_gaps": _str_list(summary.get("evidence_gaps") or summary.get("gaps")),
        "source_ids_used": _str_list(summary.get("source_ids_used") or summary.get("sources")),
    }


def normalize_review(raw: dict[str, Any], valid_ids: list[str]) -> dict[str, Any]:
    review = as_dict(raw)

    def _clean_ids(values: Any) -> list[str]:
        return [sid for sid in _str_list(values) if sid in valid_ids]

    unsupported: list[dict[str, Any]] = []
    for item in as_list(review.get("unsupported_claims")):
        if isinstance(item, dict):
            unsupported.append(
                {
                    "claim": as_text(item.get("claim")),
                    "reason": as_text(item.get("reason")),
                    "source_ids": _clean_ids(item.get("source_ids") or item.get("sources")),
                }
            )
        elif as_text(item):
            unsupported.append({"claim": as_text(item), "reason": "", "source_ids": []})

    contradictions: list[dict[str, Any]] = []
    for item in as_list(review.get("contradictions") or review.get("contradictory_findings")):
        if isinstance(item, dict):
            contradictions.append(
                {
                    "issue": as_text(item.get("issue") or item.get("claim")),
                    "sources": _clean_ids(item.get("sources") or item.get("source_ids")),
                    "note": as_text(item.get("note") or item.get("reason")),
                }
            )
        elif as_text(item):
            contradictions.append({"issue": as_text(item), "sources": [], "note": ""})

    corrections: list[dict[str, Any]] = []
    for item in as_list(review.get("corrections") or review.get("recommended_corrections")):
        if isinstance(item, dict):
            corrections.append(
                {
                    "issue": as_text(item.get("issue") or item.get("problem")),
                    "correction": as_text(item.get("correction") or item.get("recommendation")),
                }
            )
        elif as_text(item):
            corrections.append({"issue": "", "correction": as_text(item)})

    verdict = as_text(review.get("verdict") or review.get("overall_verdict")).lower()
    if verdict not in {"accept", "revise"}:
        verdict = "revise" if (unsupported or corrections) else "accept"

    confidence = as_text(review.get("confidence")).lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"

    return {
        "strengths": _str_list(review.get("strengths")),
        "unsupported_claims": unsupported,
        "contradictions": contradictions,
        "missing_information": _str_list(review.get("missing_information") or review.get("missing_perspectives")),
        "citation_issues": _str_list(review.get("citation_issues") or review.get("source_issues")),
        "corrections": corrections,
        "overall_assessment": as_text(review.get("overall_assessment") or review.get("assessment")),
        "verdict": verdict,
        "confidence": confidence,
    }


# --------------------------------------------------------------------- review gate
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
         "is", "are", "was", "were", "be", "this", "that", "it", "as", "at", "from"}


def _claim_key(value: str) -> set[str]:
    value = re.sub(r"\[\s*S\d+\s*\]", " ", value or "", flags=re.IGNORECASE)
    words = re.findall(r"[a-z0-9][a-z0-9\-]*", value.lower())
    return {w for w in words if w not in _STOP and len(w) > 2}


def _claims_match(a: str, b: str) -> bool:
    ka, kb = _claim_key(a), _claim_key(b)
    if len(ka) < 3 or len(kb) < 3:
        return False
    return len(ka & kb) / min(len(ka), len(kb)) >= 0.72


def prune_unsupported_claims(
    summary: dict[str, Any], review: dict[str, Any]
) -> tuple[dict[str, Any], int]:
    """Deterministically remove claims the Review Agent flagged as unsupported.

    The revision prompt asks the Summarizer to fix them, but a small model can
    ignore that instruction. This gate is the last line of defence before the
    report is written.
    """
    flagged = [
        c.get("claim", "")
        for c in review.get("unsupported_claims", [])
        if isinstance(c, dict) and c.get("claim")
    ]
    flagged += [
        m.removeprefix("Unverifiable:").strip()
        for m in review.get("missing_information", [])
        if isinstance(m, str) and m.lower().startswith("unverifiable:")
    ]
    flagged = [c for c in flagged if _claim_key(c)]
    if not flagged:
        return summary, 0

    removed = 0

    def _filter(items: Any) -> list[str]:
        nonlocal removed
        kept = []
        for item in items:
            text = item if isinstance(item, str) else " ".join(
                str(v) for v in item.values() if isinstance(v, str)
            )
            if any(_claims_match(text, flag) for flag in flagged):
                removed += 1
            else:
                kept.append(item)
        return kept

    summary = dict(summary)
    for field in ("key_findings", "observations", "benefits", "limitations", "evidence_gaps"):
        summary[field] = _filter(summary.get(field, []))

    themes = []
    for theme in summary.get("themes", []):
        if not isinstance(theme, dict):
            continue
        theme = dict(theme)
        theme["findings"] = _filter(theme.get("findings", []))
        if theme["findings"]:
            themes.append(theme)
    summary["themes"] = themes

    comparisons = []
    for comp in summary.get("comparisons", []):
        if not isinstance(comp, dict):
            continue
        text = f"{comp.get('aspect', '')} {comp.get('note', '')}"
        if any(_claims_match(text, flag) for flag in flagged):
            removed += 1
        else:
            comparisons.append(comp)
    summary["comparisons"] = comparisons

    remaining_text = " ".join(
        summary.get("key_findings", [])
        + summary.get("observations", [])
        + summary.get("benefits", [])
        + summary.get("limitations", [])
        + [f for t in summary.get("themes", []) for f in t.get("findings", [])]
    )
    remaining_ids = set(re.findall(r"\[S\d+\]", remaining_text))
    summary["source_ids_used"] = [
        sid for sid in summary.get("source_ids_used", []) if f"[{sid}]" in remaining_ids
    ]
    return summary, removed
