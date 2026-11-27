"""Workflow orchestration.

Stage order (each stage = one focused CrewAI crew with one agent and one task):

    Orchestrator (plan)
        → Retrieval/Search (search + extract + register)
        → Summarizer (structured findings)
        → Review (audit + corrections)
        → [optional revision] → Summarizer again
        → Orchestrator (final report)

The Information-Sharing Layer carries structured data between stages, so no
long conversational transcripts are ever passed between agents.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

from config import Settings, settings as default_settings

from crewai import Crew, Process

from .agents import build_agent_team
from .json_utils import parse_json
from .llm import build_llm
from .normalize import (
    normalize_plan,
    normalize_retrieval_note,
    normalize_review,
    normalize_summary,
    prune_unsupported_claims,
)
from .report import finalize_report
from .search import build_candidates
from .sharing_layer import InformationSharingLayer
from .tasks import planning_task, report_task, retrieval_task, review_task, summary_task


class PipelineError(RuntimeError):
    """A user-facing workflow failure."""


class ResearchPipeline:
    """Coordinates the four agents over a shared Information-Sharing Layer."""

    def __init__(
        self,
        layer: InformationSharingLayer,
        settings: Settings | None = None,
        on_event: Callable[[dict], None] | None = None,
    ) -> None:
        self.settings = settings or default_settings
        self.layer = layer
        self._on_event = on_event
        self._agents: dict[str, Any] | None = None
        self._key_index = 0

    # ------------------------------------------------------------------ helpers
    def _emit(self, stage: str, status: str, message: str) -> None:
        self.layer.emit(stage, status, message)

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        """Whether a failure is transient (quota, overload or temporary 5xx)."""
        name = type(exc).__name__.lower()
        text = str(exc).lower()
        return (
            "ratelimit" in name
            or "ratelimiterror" in name
            or "serviceunavailable" in name
            or "rate_limit_exceeded" in text
            or "rate limit reached" in text
            or "resource_exhausted" in text
            or "resource exhausted" in text
            or "high demand" in text
            or "temporarily unavailable" in text
            or "503 unavailable" in text
            or "503 -" in text
            or " 503 " in text
        )

    @staticmethod
    def _retry_delay(exc: Exception, attempt: int) -> float:
        """Honour Groq's 'try again in Ns' hint, else back off exponentially."""
        match = re.search(r"try again in\s+([\d.]+)\s*s", str(exc), re.IGNORECASE)
        hinted = float(match.group(1)) if match else 0.0
        return min(45.0, max(hinted + 1.0, 3.0 * (2**attempt)))

    def _kickoff(self, agent, task, stage: str) -> str:
        for attempt in range(4):
            try:
                crew = Crew(
                    agents=[agent],
                    tasks=[task],
                    process=Process.sequential,
                    verbose=False,
                )
                result = crew.kickoff()
                raw = getattr(result, "raw", None)
                return str(raw if raw is not None else result)
            except Exception as exc:  # noqa: BLE001 - surface a clean error to the UI
                if self._is_rate_limit(exc) and attempt < 3:
                    keys = self.settings.gemini_keys if self.settings.uses_gemini else ()
                    if self._agents and len(keys) > self._key_index + 1:
                        self._key_index += 1
                        rotated = build_llm(self.settings, api_key=keys[self._key_index])
                        for agent_obj in self._agents.values():
                            agent_obj.llm = rotated
                        message = (
                            f"Rate limit during {stage.lower()}; rotating to Gemini "
                            f"backup key {self._key_index}."
                        )
                        self.layer.warn(message)
                        self._emit(stage, "running", message)
                        continue
                    delay = self._retry_delay(exc, attempt)
                    message = f"Rate limit reached during {stage.lower()}; retrying in {delay:.0f}s…"
                    self.layer.warn(message)
                    self._emit(stage, "running", message)
                    time.sleep(delay)
                    continue
                raise PipelineError(f"{stage} failed: {exc}") from exc
        raise PipelineError(f"{stage} failed after rate-limit retries.")

    def _run_json(self, agent, task, stage: str, label: str) -> dict:
        raw = self._kickoff(agent, task, stage)
        data = parse_json(raw)
        if data is None:
            self.layer.warn(f"{label} returned non-JSON output; retrying once with a strict format reminder.")
            from crewai import Task as CrewTask

            retry = CrewTask(
                description=task.description
                + "\n\nIMPORTANT: Your previous reply was not valid JSON. "
                "Return ONLY the JSON object, with no prose, no markdown fences and no trailing text.",
                expected_output=task.expected_output,
                agent=agent,
            )
            raw = self._kickoff(agent, retry, stage)
            data = parse_json(raw)
        if not isinstance(data, dict):
            raise PipelineError(
                f"{label} did not return a usable JSON object. Raw output started with: {raw[:200]!r}"
            )
        return data

    # -------------------------------------------------------------------- stages
    def _plan(self) -> dict:
        self._emit("orchestrator.plan", "running", "Orchestrator is analysing the topic and building a research plan…")
        self.layer.start_stage("orchestrator.plan")
        task = planning_task(self._agents["orchestrator"], self.layer.topic)
        raw = parse_json(self._kickoff(self._agents["orchestrator"], task, "Planning"))
        if not isinstance(raw, dict):
            self.layer.warn("Planner returned non-JSON output; using heuristic research queries.")
            raw = {}
        plan = normalize_plan(raw, self.layer.topic)
        self.layer.plan = plan
        elapsed = self.layer.end_stage("orchestrator.plan")
        self._emit(
            "orchestrator.plan",
            "done",
            f"Plan ready: {len(plan['queries'])} queries across {len(plan['sub_questions'])} sub-questions ({elapsed:.1f}s).",
        )
        return plan

    def _retrieve(self, plan: dict) -> None:
        self._emit("retrieval", "running", "Retrieval agent is searching the web and extracting article content…")
        self.layer.start_stage("retrieval")
        task = retrieval_task(self._agents["retriever"], self.layer.topic, plan)
        note: dict[str, Any] = {}
        try:
            note = normalize_retrieval_note(
                self._run_json(self._agents["retriever"], task, "Retrieval", "Retrieval agent"),
                len(self.layer.all_sources()),
            )
        except PipelineError as exc:
            self.layer.warn(f"Retrieval agent step failed ({exc}); falling back to deterministic search.")

        if not self.layer.all_sources():
            self.layer.warn("No sources were registered by the agent; running the built-in search fallback.")
            candidates = build_candidates(self.layer.topic, plan["queries"], self.settings)
            self.layer.register_many(candidates)

        if not self.layer.all_sources():
            raise PipelineError(
                "No research sources could be retrieved. Check your internet connection "
                "or try a broader research topic."
            )

        note["source_count"] = len(self.layer.all_sources())
        self.layer.retrieval_note = note
        elapsed = self.layer.end_stage("retrieval")
        full_text = sum(1 for s in self.layer.all_sources() if s.has_full_text)
        self._emit(
            "retrieval",
            "done",
            f"{len(self.layer.all_sources())} sources registered ({full_text} with full text) ({elapsed:.1f}s).",
        )
        if len(self.layer.all_sources()) < 3:
            self.layer.warn("Fewer than 3 sources were retrieved; the report's evidence base is thin.")

    def _summarize(self, corrections: list[dict] | None = None) -> dict:
        label = "Summarizer is revising findings after review…" if corrections else "Summarizer is analysing the sources…"
        self._emit("summarizer", "running", label)
        self.layer.start_stage("summarizer")
        task = summary_task(
            self._agents["summarizer"],
            self.layer.topic,
            self.layer,
            self.settings,
            corrections=corrections,
        )
        raw = self._run_json(self._agents["summarizer"], task, "Summarisation", "Summarizer agent")
        summary = normalize_summary(raw)
        if not any(summary[key] for key in ("themes", "key_findings", "overview", "benefits", "limitations")):
            raise PipelineError("The Summarizer returned an empty summary. Try running the topic again.")
        self.layer.summary = summary
        elapsed = self.layer.end_stage("summarizer")
        findings = len(summary["key_findings"]) + sum(len(t["findings"]) for t in summary["themes"])
        self._emit("summarizer", "done", f"Summary built with {findings} cited findings ({elapsed:.1f}s).")
        return summary

    def _review(self) -> dict:
        self._emit("review", "running", "Review agent is auditing claims against the sources…")
        self.layer.start_stage("review")
        task = review_task(
            self._agents["reviewer"],
            self.layer.topic,
            self.layer.summary,
            self.layer,
            evidence_chars=self.settings.summarizer_source_chars,
        )
        raw = self._run_json(self._agents["reviewer"], task, "Review", "Review agent")
        review = normalize_review(raw, [s.id for s in self.layer.all_sources()])
        self.layer.review = review
        elapsed = self.layer.end_stage("review")
        self._emit(
            "review",
            "done",
            f"Review complete: verdict '{review['verdict']}', "
            f"{len(review['unsupported_claims'])} unsupported claim(s), "
            f"{len(review['corrections'])} correction(s) ({elapsed:.1f}s).",
        )
        return review

    def _report(self) -> dict:
        self._emit("orchestrator.report", "running", "Orchestrator is writing the final research report…")
        self.layer.start_stage("orchestrator.report")
        task = report_task(
            self._agents["orchestrator"],
            self.layer.topic,
            self.layer.plan,
            self.layer.summary,
            self.layer.review,
            self.layer,
        )
        markdown = self._kickoff(self._agents["orchestrator"], task, "Report generation")
        if len(markdown.strip()) < 300:
            raise PipelineError("The Orchestrator returned a report that is too short to be usable.")
        elapsed = self.layer.end_stage("orchestrator.report")
        runtime = sum(self.layer.timings.values())
        report = finalize_report(self.layer, markdown, self.settings, runtime)
        self._emit(
            "orchestrator.report",
            "done",
            f"Report assembled: {report['word_count']} words, "
            f"{len(report['references'])} verified references ({elapsed:.1f}s).",
        )
        return report

    # ----------------------------------------------------------------------- run
    def run(self, topic: str) -> InformationSharingLayer:
        topic = (topic or "").strip()
        if len(topic) < 3:
            raise PipelineError("Please enter a research topic with at least 3 characters.")

        started = time.perf_counter()
        self.layer.topic = topic
        self.layer.emit("system", "running", f"Starting multi-agent research on: {topic}")

        self._agents = build_agent_team(self.layer, self.settings)

        plan = self._plan()
        self._retrieve(plan)
        self._summarize()

        review = self._review()
        rounds = 0
        while (
            self.settings.enable_revision
            and review.get("verdict") == "revise"
            and review.get("corrections")
            and rounds < self.settings.max_revision_rounds
        ):
            rounds += 1
            self.layer.revision_applied = True
            self._emit("summarizer", "running", f"Applying reviewer corrections (revision {rounds})…")
            self._summarize(corrections=review["corrections"])
            review = self._review()

        summary, pruned = prune_unsupported_claims(self.layer.summary, review)
        if pruned:
            self.layer.summary = summary
            self.layer.warn(
                f"Removed {pruned} reviewer-flagged claim(s) before writing the report."
            )

        self._report()

        total = round(time.perf_counter() - started, 1)
        self.layer.timings["total"] = total
        self.layer.emit("system", "done", f"Research complete in {total:.1f}s.")
        return self.layer


def run_pipeline(
    topic: str,
    settings: Settings | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> InformationSharingLayer:
    """Convenience entry point used by the Streamlit app and CLI."""
    layer = InformationSharingLayer(on_event=on_event)
    pipeline = ResearchPipeline(layer, settings=settings, on_event=on_event)
    return pipeline.run(topic)
