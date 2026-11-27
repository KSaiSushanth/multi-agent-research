"""Multi-Agent Research System — Streamlit interface.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import traceback
from dataclasses import replace

import streamlit as st

from config import settings as base_settings
from research_system.json_utils import truncate
from research_system.llm import build_llm
from research_system.pipeline import PipelineError, ResearchPipeline
from research_system.report import build_json_text, slugify
from research_system.sharing_layer import InformationSharingLayer

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGES = [
    ("orchestrator.plan", "1 · Orchestrator", "Topic analysis & research plan"),
    ("retrieval", "2 · Retrieval / Search", "Web search, extraction & source registry"),
    ("summarizer", "3 · Summarizer", "Structured findings with source IDs"),
    ("review", "4 · Review", "Claim audit, citation check & corrections"),
    ("orchestrator.report", "5 · Orchestrator", "Final report assembly"),
]
STAGE_KEYS = [key for key, _, _ in STAGES]

EXAMPLES = [
    "Custom topic…",
    "Effectiveness of large language models in education",
    "Impact of remote work on employee productivity",
    "Applications of CRISPR gene editing in medicine",
    "Microplastics in the ocean: ecological and health impacts",
    "Efficiency and limitations of solar photovoltaic energy",
]

CSS = """
<style>
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        border-radius: 14px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
        border: 1px solid rgba(148, 163, 184, .25);
    }
    .hero h1 { color: #f8fafc; font-size: 1.9rem; margin: 0 0 .4rem 0; letter-spacing: -.02em; }
    .hero p { color: #cbd5e1; margin: 0; font-size: .95rem; }
    .flow {
        display: flex; flex-wrap: wrap; gap: .4rem; margin-top: 1rem; align-items: center;
        font-size: .8rem; color: #e2e8f0;
    }
    .flow span.chip {
        background: rgba(59, 130, 246, .18); border: 1px solid rgba(96, 165, 250, .45);
        padding: .28rem .6rem; border-radius: 999px; white-space: nowrap;
    }
    .flow span.arrow { color: #94a3b8; }
    .small-note { color: #64748b; font-size: .82rem; }
</style>
"""


# --------------------------------------------------------------------------- sidebar
def render_sidebar():
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        provider = st.selectbox(
            "Provider",
            ["Groq", "Gemini"],
            index=1 if base_settings.uses_gemini else 0,
            key="provider_select",
            help="Groq is the default (project spec). Gemini is an optional switch for higher free-tier limits.",
        )
        provider_key = "gemini" if provider == "Gemini" else "groq"
        model_name = base_settings.gemini_model if provider_key == "gemini" else base_settings.model
        st.markdown(
            f"**Provider:** {provider}  \n"
            f"**Model:** `{model_name}`  \n"
            f"**Agents:** 4 + sharing layer"
        )

        env_key = base_settings.gemini_api_key if provider_key == "gemini" else base_settings.groq_api_key
        env_name = "GEMINI_API_KEY" if provider_key == "gemini" else "GROQ_API_KEY"
        typed_key = st.text_input(
            f"{provider} API key",
            value="",
            type="password",
            key=f"{provider_key}_api_key_input",
            placeholder="(leave empty to use .env)",
            help=f"Only needed if {env_name} is not set in your .env file. The key stays in this session.",
        )
        effective_key = typed_key.strip() or env_key
        if effective_key:
            st.success(f"{provider} key detected.", icon="✅")
        else:
            st.error(f"No {env_name} found.", icon="🔑")
            st.caption(f"Create a `.env` file with `{env_name}=...` or paste a key above.")

        with st.expander("Advanced settings", expanded=False):
            max_sources = st.slider("Max sources", 4, 12, base_settings.max_sources)
            max_queries = st.slider("Search queries", 3, 8, base_settings.max_queries)
            temperature = st.slider("Temperature", 0.0, 0.8, base_settings.temperature, 0.05)
            revision = st.checkbox(
                "Allow one revision round after review",
                value=base_settings.enable_revision,
                help="If the Review Agent asks for revisions, the Summarizer fixes the summary before the report is written.",
            )

        st.divider()
        st.markdown("**Workflow**")
        st.caption("Orchestrator → Retrieval/Search → Summarizer → Review → Orchestrator → Final Report")
        st.markdown(
            "<span class='small-note'>Sources are registered once (S1, S2, …) and the same IDs "
            "are used in the summary, the review and the final references.</span>",
            unsafe_allow_html=True,
        )

        cfg = replace(
            base_settings,
            llm_provider=provider_key,
            groq_api_key=effective_key if provider_key == "groq" else base_settings.groq_api_key,
            gemini_api_key=effective_key if provider_key == "gemini" else base_settings.gemini_api_key,
            max_sources=max_sources,
            max_queries=max_queries,
            temperature=temperature,
            enable_revision=revision,
        )
        return cfg


# ----------------------------------------------------------------------------- results
def _source_card(source, index: int) -> None:
    status = "full text" if source.has_full_text else "snippet only"
    with st.expander(f"[{source.id}] {truncate(source.title, 110)}", expanded=index < 2):
        meta = []
        if source.authors:
            meta.append(f"**Authors:** {truncate(source.authors, 200)}")
        if source.year:
            meta.append(f"**Year:** {source.year}")
        if source.venue:
            meta.append(f"**Venue:** {source.venue}")
        if source.doi:
            meta.append(f"**DOI:** [{source.doi}](https://doi.org/{source.doi})")
        meta.append(f"**Domain:** {source.domain} · **Evidence:** {status}")
        meta.append(f"**URL:** [{source.url}]({source.url})")
        st.markdown("  \n".join(meta))
        excerpt = source.evidence or source.snippet
        if excerpt:
            st.caption(truncate(excerpt, 900))


def render_summary(summary: dict) -> None:
    if summary.get("overview"):
        st.markdown(f"**Synthesis.** {summary['overview']}")
    for theme in summary.get("themes", []):
        st.markdown(f"#### {theme['theme']}")
        for finding in theme.get("findings", []):
            st.markdown(f"- {finding}")
    if summary.get("key_findings"):
        st.markdown("#### Key findings")
        for item in summary["key_findings"]:
            st.markdown(f"- {item}")
    col_a, col_b = st.columns(2)
    with col_a:
        if summary.get("benefits"):
            st.markdown("#### Benefits")
            for item in summary["benefits"]:
                st.markdown(f"- {item}")
        if summary.get("observations"):
            st.markdown("#### Observations")
            for item in summary["observations"]:
                st.markdown(f"- {item}")
    with col_b:
        if summary.get("limitations"):
            st.markdown("#### Limitations")
            for item in summary["limitations"]:
                st.markdown(f"- {item}")
        if summary.get("evidence_gaps"):
            st.markdown("#### Evidence gaps")
            for item in summary["evidence_gaps"]:
                st.markdown(f"- {item}")
    if summary.get("comparisons"):
        st.markdown("#### Comparisons")
        for item in summary["comparisons"]:
            ids = ", ".join(f"[{sid}]" for sid in item.get("sources", []))
            st.markdown(
                f"- **{item.get('aspect') or 'Aspect'}** ({item.get('agreement')}) {ids} — {item.get('note', '')}"
            )


def render_review(review: dict) -> None:
    verdict = review.get("verdict", "n/a")
    colour = "#16a34a" if verdict == "accept" else "#d97706"
    st.markdown(
        f"<span style='color:{colour};font-weight:600'>Verdict: {verdict.upper()}</span> "
        f"· confidence: {review.get('confidence', 'n/a')}",
        unsafe_allow_html=True,
    )
    if review.get("overall_assessment"):
        st.markdown(review["overall_assessment"])

    if review.get("strengths"):
        st.markdown("#### Strengths")
        for item in review["strengths"]:
            st.markdown(f"- {item}")
    if review.get("unsupported_claims"):
        st.markdown("#### Unsupported or questionable claims")
        for item in review["unsupported_claims"]:
            ids = ", ".join(f"[{sid}]" for sid in item.get("source_ids", []))
            st.markdown(f"- **{item.get('claim', '')}**  \n  {item.get('reason', '')} {ids}".rstrip())
    if review.get("contradictions"):
        st.markdown("#### Contradictions")
        for item in review["contradictions"]:
            st.markdown(f"- **{item.get('issue', '')}** — {item.get('note', '')}")
    if review.get("missing_information"):
        st.markdown("#### Missing information")
        for item in review["missing_information"]:
            st.markdown(f"- {item}")
    if review.get("citation_issues"):
        st.markdown("#### Citation issues")
        for item in review["citation_issues"]:
            st.markdown(f"- {item}")
    if review.get("corrections"):
        st.markdown("#### Recommended corrections")
        for item in review["corrections"]:
            st.markdown(f"- {item.get('issue', 'Issue')}: {item.get('correction', '')}")


def render_results(result: dict) -> None:
    layer: InformationSharingLayer = result["layer"]
    report = layer.report
    sources = layer.all_sources()
    full_text = sum(1 for s in sources if s.has_full_text)

    st.divider()
    st.markdown(f"## {report.get('title', 'Research report')}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sources", len(sources))
    m2.metric("Full-text sources", full_text)
    m3.metric("Review verdict", str(layer.review.get("verdict", "n/a")).title())
    m4.metric("Runtime", f"{result['elapsed']:.0f}s")

    if layer.revision_applied:
        st.info("The Review Agent requested corrections; the Summarizer revised the findings before the report was written.", icon="🔁")

    markdown_text = report.get("markdown", "")
    json_text = build_json_text(layer, result["settings"])
    slug = slugify(report.get("title") or layer.topic)

    dl1, dl2, _ = st.columns([1, 1, 2])
    dl1.download_button(
        "⬇️ Download Markdown",
        data=markdown_text,
        file_name=f"{slug}.md",
        mime="text/markdown",
    )
    dl2.download_button(
        "⬇️ Download JSON",
        data=json_text,
        file_name=f"{slug}.json",
        mime="application/json",
    )

    tab_report, tab_sources, tab_summary, tab_review, tab_activity = st.tabs(
        ["📄 Report", "🔗 Sources & References", "🧩 Summary", "🧐 Review", "📊 Activity"]
    )

    with tab_report:
        st.markdown(markdown_text)

    with tab_sources:
        st.markdown("### References")
        cited = set(report.get("cited_source_ids", []))
        for source in sources:
            marker = "✅ cited" if source.id in cited else "— not cited"
            st.markdown(f"- **[{source.id}]** [{source.title}]({source.url}) · {marker}")
        st.markdown("### Source details")
        for index, source in enumerate(sources):
            _source_card(source, index)

    with tab_summary:
        if layer.summary:
            render_summary(layer.summary)
        else:
            st.caption("No summary available.")
        with st.expander("Raw summary JSON"):
            st.json(layer.summary)

    with tab_review:
        if layer.review:
            render_review(layer.review)
        else:
            st.caption("No review available.")
        with st.expander("Raw review JSON"):
            st.json(layer.review)

    with tab_activity:
        if layer.timings:
            st.markdown("#### Stage timings")
            for stage, seconds in layer.timings.items():
                st.markdown(f"- **{stage}** — {seconds:.1f}s")
        st.markdown("#### Research plan")
        st.json(layer.plan)
        if layer.warnings:
            st.markdown("#### Quality notes")
            for warning in layer.warnings:
                st.warning(warning)
        with st.expander("Event log"):
            st.dataframe(layer.events, width="stretch", hide_index=True)


# --------------------------------------------------------------------------------- run
def execute_research(topic: str, cfg) -> None:
    status = st.status("Multi-agent research in progress…", expanded=True)
    progress = st.progress(0.0)
    completed: set[str] = set()

    icons = {"running": "⏳", "done": "✅", "warning": "⚠️", "error": "❌"}

    def on_event(event: dict) -> None:
        stage = event.get("stage", "system")
        status.write(f"{icons.get(event.get('status'), '•')} **{stage}** — {event.get('message', '')}")
        if event.get("status") == "done" and stage in STAGE_KEYS:
            completed.add(stage)
        progress.progress(min(1.0, len(completed) / len(STAGE_KEYS)))

    layer = InformationSharingLayer(on_event=on_event)
    pipeline = ResearchPipeline(layer, settings=cfg, on_event=on_event)

    try:
        build_llm(cfg)  # fail fast on a missing key
        pipeline.run(topic)
    except PipelineError as exc:
        status.update(label="Research failed", state="error", expanded=True)
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        status.update(label="Research failed", state="error", expanded=True)
        st.error(f"Unexpected error: {exc}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
        return

    elapsed = layer.timings.get("total", 0.0)
    progress.progress(1.0)
    status.update(label=f"Research complete in {elapsed:.0f}s", state="complete", expanded=False)

    st.session_state["result"] = {"layer": layer, "elapsed": elapsed, "settings": cfg}


# -------------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>🔬 Multi-Agent Research System</h1>
            <p>Automated literature research: plan → retrieve → summarise → review → report,
            with every claim traceable to a verified source.</p>
            <div class="flow">
                <span class="chip">Orchestrator</span><span class="arrow">→</span>
                <span class="chip">Retrieval / Search</span><span class="arrow">→</span>
                <span class="chip">Summarizer</span><span class="arrow">→</span>
                <span class="chip">Review</span><span class="arrow">→</span>
                <span class="chip">Orchestrator</span><span class="arrow">→</span>
                <span class="chip">Final Report</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = render_sidebar()

    def _apply_example() -> None:
        choice = st.session_state.get("example_choice", EXAMPLES[0])
        if choice != EXAMPLES[0]:
            st.session_state["topic_input"] = choice

    st.selectbox("Example topics", EXAMPLES, index=0, key="example_choice", on_change=_apply_example)
    topic = st.text_input(
        "Research topic",
        key="topic_input",
        placeholder="e.g. The impact of generative AI on software engineering productivity",
        label_visibility="collapsed",
    )
    submitted = st.button("🚀 Generate Research Report", type="primary")

    st.caption(
        f"Runs four specialised agents on {cfg.provider_label}'s `{cfg.active_model}`. "
        "Typical runtime: 40–120 seconds depending on the topic."
    )

    if submitted:
        if not topic.strip():
            st.warning("Please enter a research topic first.")
        elif not cfg.is_configured:
            st.error(
                f"A {cfg.provider_label} API key is required. Add the key to `.env` "
                "or paste it in the sidebar."
            )
        else:
            execute_research(topic.strip(), cfg)

    if "result" in st.session_state:
        render_results(st.session_state["result"])
        if st.button("Clear results", type="secondary"):
            st.session_state.pop("result", None)
            st.rerun()


if __name__ == "__main__":
    main()
