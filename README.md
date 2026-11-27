# 🔬 Multi-Agent Research System

An automated research pipeline built with **CrewAI**, using **Groq** (`openai/gpt-oss-20b`)
by default with an optional **Gemini** switch for higher free-tier limits. Give it a topic;
four specialised agents plan the research, retrieve credible sources, summarise the evidence,
critically review it, and produce a structured, citation-linked research report.

```
Orchestrator → Retrieval/Search → Summarizer → Review → Orchestrator → Final Report
```

---

## Features

- **Four specialised agents** — planning/coordination, retrieval, summarisation and critical review.
- **Information-Sharing Layer** — a shared, structured bus with a single source registry
  (`S1`, `S2`, …) that is preserved from retrieval through to the references.
- **Real web retrieval** — DDGS search + concurrent page fetching + Trafilatura article extraction.
- **One provider at a time** — Groq `openai/gpt-oss-20b` by default; set `LLM_PROVIDER=gemini` to use Gemini instead. No fallback switching mid-run.
- **Anti-hallucination by construction** — references are generated from the source registry,
  citations to unknown IDs are stripped, and snippet-only sources are labelled as weaker evidence.
- **Fast** — concurrent searches/fetches, one LLM call per stage, compact structured hand-offs.
- **Streamlit UI** — live agent status, progress, structured report, clickable references,
  Markdown/JSON downloads.

---

## Project structure

```
Major Project/
├── app.py                      # Streamlit interface
├── cli.py                      # headless runner (writes reports/*.md + *.json)
├── config.py                   # settings loaded from environment
├── requirements.txt
├── .env.example
└── research_system/
    ├── agents.py               # the four CrewAI agents (roles, goals, backstories)
    ├── tasks.py                # one focused CrewAI task per stage
    ├── prompts.py              # concise prompt templates
    ├── pipeline.py             # workflow orchestration + revision loop
    ├── sharing_layer.py        # Information-Sharing Layer + source registry
    ├── search.py               # DDGS search, fetching, extraction, scoring
    ├── tools.py                # web_research tool used by the Retrieval agent
    ├── normalize.py            # schema coercion for LLM output
    ├── report.py               # citation sanitising, headings, references, exports
    ├── json_utils.py           # tolerant JSON parsing helpers
    └── llm.py                  # Groq-only CrewAI LLM factory
```

---

## Setup

**Requirements:** Python 3.10+ and a Groq API key ([console.groq.com](https://console.groq.com/keys)). Optionally, a Gemini API key ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) if you switch providers.

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Configure the API key
copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
# then edit .env and set GROQ_API_KEY=gsk_...
```

`.env`:

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

To use Gemini instead (e.g. for higher free-tier token limits):
```ini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
# GEMINI_API_KEY_2=backup_key   # optional: rotates in automatically on a 429
```
You can also pick the provider from the Streamlit sidebar without editing `.env`.

---

## Run

```bash
streamlit run app.py
```

Then enter a topic and press **Generate Research Report**. Typical runtime is
**40–120 seconds**, depending on how many pages are fetched.

Headless alternative:

```bash
python cli.py "Impact of remote work on employee productivity"
# writes reports/<slug>.md and reports/<slug>.json
```

---

## How the workflow runs

| Stage | Agent | What happens | Output |
|---|---|---|---|
| 1 | Orchestrator | Understands the topic, defines objectives and 5–6 search queries | Structured research plan |
| 2 | Retrieval/Search | Runs the queries concurrently, fetches pages, extracts text and metadata, registers sources | `S1…Sn` registry with full text or snippets |
| 3 | Summarizer | Groups findings into themes, extracts benefits/limitations, compares studies | Citation-linked summary JSON |
| 4 | Review | Audits every claim against the sources, validates citations, finds contradictions and gaps | Review JSON + verdict (`accept`/`revise`) |
| 4b | Summarizer *(conditional)* | Applies the reviewer's corrections (max one round) | Corrected summary |
| 5 | Orchestrator | Writes sections 1–10 of the report from the validated material | Final Markdown report |

The **Information-Sharing Layer** carries only the structured slice each stage needs
(`sources_for_summary()`, `source_metadata_for_review()`, `reference_ids_for_report()`),
so agents never exchange long conversational transcripts.

---

## Hallucination prevention

1. **Registry-only citations** — the Orchestrator is given the exact list of valid IDs and
   told to cite only those. Any `[S#]` that does not exist is removed in `report.py` and logged
   as a quality note.
2. **References are generated in code**, not by the model: title, authors, year, venue, DOI and
   URL come straight from the retrieved metadata. Missing fields are simply omitted.
3. **Snippet-only sources are labelled** in the summariser prompt and in the reference list.
4. **The Review Agent must flag unsupported claims** and its verdict can trigger a revision
   before the report is written.
5. **No silent fallback** — exactly one provider is active per run; the app never quietly switches backends on failure.

---

## Performance choices

- Searches run concurrently (`ThreadPoolExecutor`), as do page fetches (8 workers by default).
- Only the most promising ~16 URLs are fetched, capped at `MAX_SOURCES` registered sources.
- Each stage makes exactly one LLM call (plus at most one JSON-format retry and one revision round).
- Prompts pass truncated evidence (`SUMMARIZER_SOURCE_CHARS`, default 1800 chars/source).
- CrewAI telemetry/tracing is disabled to avoid startup and request overhead.

---

## Configuration

All settings are optional environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` (default) or `gemini` |
| `GROQ_API_KEY` | — | Required when `LLM_PROVIDER=groq` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model used by all four agents |
| `GEMINI_API_KEY` | — | Required when `LLM_PROVIDER=gemini` |
| `GEMINI_API_KEY_2` … `_5` | — | Optional backup keys, rotated on rate-limit errors |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Gemini model used by all four agents (`gemini-3.8-flash` may return 503 "high demand") |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | `3072` | Max output tokens per call (lower = faster and kinder to the 8k TPM limit) |
| `LLM_REASONING_EFFORT` | `low` | gpt-oss reasoning effort (`low`/`medium`/`high`; empty disables) |
| `MAX_QUERIES` | `6` | Search queries generated by the Orchestrator |
| `RESULTS_PER_QUERY` | `6` | DDGS results per query |
| `MAX_SOURCES` | `8` | Maximum registered sources |
| `FETCH_TIMEOUT` | `12` | Page fetch timeout (seconds) |
| `SUMMARIZER_SOURCE_CHARS` | `1200` | Evidence chars per source (shared by summarizer and reviewer — keep low for Groq's 8k TPM limit) |
| `ENABLE_REVISION` | `true` | Allow one revision round after review |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GROQ_API_KEY is not set` | Create `.env` from `.env.example` and add your key, or paste it in the sidebar. |
| `No research sources could be retrieved` | Check your internet connection / proxy; try a broader topic. |
| `model_not_found` / 404 from Groq | Confirm the model is enabled for your account, or set `GROQ_MODEL`. |
| Rate-limit errors (`8000 TPM`) | The app now retries automatically with backoff. If it persists, lower `MAX_SOURCES`, `SUMMARIZER_SOURCE_CHARS` and `LLM_MAX_TOKENS` in `.env`, or wait a minute. |
| Report is thin | Increase `MAX_SOURCES` and `MAX_QUERIES`. |

---

## Notes

- PDFs are kept as **snippet-only** sources (Trafilatura extracts HTML article text).
- The UI shows which sources were cited and which were retrieved but unused.
- `python cli.py --help` documents the headless options.
