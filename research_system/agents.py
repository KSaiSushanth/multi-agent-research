"""The four specialised CrewAI agents.

Agent creation only — prompts/tasks live in ``prompts.py``/``tasks.py`` and
coordination lives in ``pipeline.py``.
"""
from __future__ import annotations
from config import Settings
from crewai import Agent
from .llm import build_llm
from .sharing_layer import InformationSharingLayer
from .tools import WebResearchTool

def _agent(**kwargs) -> Agent:
    """Shared, low-latency agent defaults."""
    return Agent(
        verbose=False,
        allow_delegation=False,
        cache=False,
        max_retry_limit=1,
        respect_context_window=True,
        **kwargs,
    )


def build_agent_team(
    layer: InformationSharingLayer,
    settings: Settings,
    llm=None,
) -> dict[str, Agent]:
    """Create one instance of each of the four agents for a single run."""
    llm = llm or build_llm(settings)

    orchestrator = _agent(
        role="Research Coordinator and Decision Manager",
        goal=(
            "Plan the research, assign clear tasks to the retrieval, summarisation and "
            "review agents, and synthesise their validated outputs into an accurate, "
            "well-structured research report."
        ),
        backstory=(
            "You lead a small research team. You never invent findings or references: "
            "every statement in your report must come from the material your team supplied. "
            "You keep the work focused, fast and evidence-driven."
        ),
        llm=llm,
        max_iter=3,
    )

    retriever = _agent(
        role="Research Specialist and Information Retriever",
        goal=(
            "Find credible, relevant research sources for the topic, extract their content, "
            "and register them with complete verifiable metadata and stable source IDs."
        ),
        backstory=(
            "You are a meticulous research librarian. You prefer peer-reviewed papers, "
            "university and government publications and official industry research. "
            "You never fabricate papers, publication details or URLs, and you clearly mark "
            "sources where only a snippet is available."
        ),
        llm=llm,
        tools=[WebResearchTool(layer=layer, settings=settings, topic=layer.topic)],
        max_iter=6,
    )

    summarizer = _agent(
        role="Research Analyst and Information Summarizer",
        goal=(
            "Turn retrieved research material into a structured, citation-linked summary of "
            "findings, benefits, limitations, agreements and disagreements."
        ),
        backstory=(
            "You are a careful analyst who works only from the supplied sources. "
            "You group findings into themes, attach the correct source IDs to every claim, "
            "and never introduce facts or citations that are not in the material."
        ),
        llm=llm,
        max_iter=3,
    )

    reviewer = _agent(
        role="Critical Research Reviewer and Quality Analyst",
        goal=(
            "Audit the summary against the retrieved sources, flag unsupported or "
            "contradictory claims, validate citations, and recommend precise corrections."
        ),
        backstory=(
            "You are a demanding peer reviewer. You verify every claim against the evidence, "
            "preserve genuine disagreement between studies, and refuse to let unverified "
            "statements pass as established fact. You never invent evidence."
        ),
        llm=llm,
        max_iter=3,
    )

    return {
        "orchestrator": orchestrator,
        "retriever": retriever,
        "summarizer": summarizer,
        "reviewer": reviewer,
    }
