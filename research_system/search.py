"""Web retrieval: DDGS search + concurrent page fetching + Trafilatura extraction.

Everything here is deterministic Python I/O (no LLM calls). The Retrieval
Agent decides *what* to search for; this module performs the search and turns
the raw web pages into clean, scored research candidates.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlparse

import requests

from config import Settings

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Domains that are never useful as research evidence.
_BLOCKED_DOMAINS = {
    "pinterest.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "quora.com",
    "brainly.com",
    "answers.yahoo.com",
    "coursehero.com",
    "chegg.com",
}

# Domain credibility tiers (0..1). Longest suffix match wins.
_HIGH_CREDIBILITY = (
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "nih.gov",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "ieee.org",
    "dl.acm.org",
    "mdpi.com",
    "wiley.com",
    "tandfonline.com",
    "jstor.org",
    "plos.org",
    "frontiersin.org",
    "bmj.com",
    "nejm.org",
    "thelancet.com",
    "cell.com",
    "sagepub.com",
    "emerald.com",
    "semanticscholar.org",
    "openalex.org",
    "who.int",
    "worldbank.org",
    "oecd.org",
    "un.org",
    "europa.eu",
    "cdc.gov",
    "nasa.gov",
    "oecd-ilibrary.org",
    "ssrn.com",
    "researchgate.net",
)
_MEDIUM_CREDIBILITY = (
    "wikipedia.org",
    "ourworldindata.org",
    "pewresearch.org",
    "statista.com",
    "mckinsey.com",
    "deloitte.com",
    "pwc.com",
    "gartner.com",
    "forbes.com",
    "hbr.org",
    "economist.com",
    "reuters.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "theguardian.com",
    "sciencedaily.com",
    "phys.org",
    "medicalnewstoday.com",
    "healthline.com",
    "medium.com",
    "substack.com",
    "reddit.com",
    "youtube.com",
)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "with", "by",
    "from", "at", "as", "is", "are", "was", "were", "be", "been", "being", "this",
    "that", "these", "those", "it", "its", "how", "what", "why", "when", "which",
    "who", "can", "could", "should", "would", "will", "do", "does", "did", "not",
    "about", "into", "than", "then", "there", "their", "has", "have", "had", "use",
    "using", "used", "study", "studies", "research", "paper", "review", "effect",
    "effects", "impact", "impacts", "role", "analysis", "based", "new", "between",
    "among", "over", "under", "more", "most", "some", "such", "also", "may", "might",
    "we", "our", "you", "your", "they", "them", "he", "she", "his", "her", "but",
}

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


@dataclass
class SearchHit:
    query: str
    title: str
    url: str
    snippet: str


# --------------------------------------------------------------------------- search
def _import_ddgs():
    try:
        from ddgs import DDGS  # ddgs >= 9

        return DDGS
    except ImportError:  # pragma: no cover - legacy package name
        from duckduckgo_search import DDGS  # type: ignore

        return DDGS


def _search_one(query: str, max_results: int) -> list[SearchHit]:
    """Run a single DDGS text search, tolerating provider hiccups."""
    DDGS = _import_ddgs()
    attempts = ({"backend": "duckduckgo"}, {"backend": "auto"}, {})
    for kwargs in attempts:
        try:
            with DDGS() as ddgs:
                raw = ddgs.text(query, max_results=max_results, **kwargs) or []
            hits: list[SearchHit] = []
            for item in raw:
                url = (item.get("href") or item.get("url") or "").strip()
                title = (item.get("title") or "").strip()
                snippet = (item.get("body") or item.get("snippet") or "").strip()
                if url and title:
                    hits.append(SearchHit(query=query, title=title, url=url, snippet=snippet))
            if hits:
                return hits
        except Exception as exc:  # noqa: BLE001 - provider errors vary wildly
            logger.debug("DDGS search failed for %r (%s): %s", query, kwargs, exc)
    return []


def search_many(queries: Iterable[str], max_results: int, workers: int) -> list[SearchHit]:
    """Search all queries concurrently and de-duplicate by URL."""
    unique_queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not unique_queries:
        return []

    results: list[SearchHit] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(unique_queries)))) as pool:
        futures = {pool.submit(_search_one, query, max_results): query for query in unique_queries}
        for future in as_completed(futures):
            try:
                results.extend(future.result())
            except Exception as exc:  # noqa: BLE001
                logger.warning("Search task failed: %s", exc)

    seen: set[str] = set()
    deduped: list[SearchHit] = []
    for hit in results:
        key = _url_key(hit.url)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(hit)
    return deduped


# ------------------------------------------------------------------------ extraction
def _url_key(url: str) -> str:
    try:
        parts = urlparse(url)
    except ValueError:
        return url.lower()
    return f"{parts.netloc.lower().replace('www.', '')}{parts.path.rstrip('/')}".lower()


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except ValueError:
        return ""


def _title_key(title: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", (title or "").lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _titles_match(a: str, b: str) -> bool:
    """True when two titles are the same paper (one may be truncated with '…')."""
    a, b = _title_key(a), _title_key(b)
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= 30 and longer.startswith(shorter)


def credibility_score(domain: str) -> float:
    """Heuristic 0..1 credibility based on the publishing domain."""
    domain = domain.lower()
    if not domain:
        return 0.0
    for suffix in (".edu", ".gov", ".ac.uk", ".edu.au", ".ac.in", ".gov.uk", ".int"):
        if domain.endswith(suffix):
            return 1.0
    for known in _HIGH_CREDIBILITY:
        if domain == known or domain.endswith("." + known):
            return 0.95
    for known in _MEDIUM_CREDIBILITY:
        if domain == known or domain.endswith("." + known):
            return 0.6
    if domain.endswith(".org"):
        return 0.55
    return 0.4


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def relevance_score(topic: str, queries: list[str], text: str) -> float:
    """Share of topic/query keywords that appear in the text (0..1)."""
    keywords = _tokens(topic)
    for query in queries:
        keywords |= _tokens(query)
    if not keywords:
        return 0.0
    haystack = _tokens(text)
    if not haystack:
        return 0.0
    overlap = len(keywords & haystack)
    return min(1.0, overlap / max(4, len(keywords) * 0.55))


def _extract_year(value: str | None) -> str:
    if not value:
        return ""
    match = _YEAR_RE.search(str(value))
    return match.group(1) if match else ""


def _extract_doi(text: str, url: str) -> str:
    for candidate in (url or "", text or ""):
        match = _DOI_RE.search(candidate)
        if match:
            return match.group(0).rstrip(".,;)")
    return ""


def fetch_page(url: str, timeout: int, max_chars: int) -> dict[str, Any]:
    """Download one page and extract its main article text + metadata."""
    result: dict[str, Any] = {
        "url": url,
        "content": "",
        "content_status": "snippet_only",
        "title": "",
        "authors": "",
        "year": "",
        "venue": "",
        "doi": "",
    }
    try:
        response = requests.get(url, headers=_HEADERS, timeout=timeout, allow_redirects=True)
        if response.status_code != 200:
            return result
        content_type = response.headers.get("content-type", "").lower()
        if "pdf" in content_type or url.lower().endswith(".pdf"):
            return result  # PDFs are kept as snippet-only sources
        if "html" not in content_type and "xml" not in content_type and content_type:
            return result

        html = response.text
        if len(html) > 5_000_000:
            html = html[:5_000_000]

        try:
            import trafilatura

            metadata = None
            try:
                metadata = trafilatura.extract_metadata(html, default_url=url)
            except Exception:  # noqa: BLE001
                metadata = None

            text = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
                deduplicate=True,
            ) or ""

            if metadata is not None:
                result["title"] = (getattr(metadata, "title", "") or "").strip()
                result["authors"] = (getattr(metadata, "author", "") or "").strip()
                result["year"] = _extract_year(getattr(metadata, "date", ""))
                result["venue"] = (getattr(metadata, "sitename", "") or "").strip()
                result["doi"] = _extract_doi(
                    f"{getattr(metadata, 'doi', '') or ''} {text[:3000]}", url
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Trafilatura failed for %s: %s", url, exc)
            text = ""

        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) >= 400:
            result["content"] = text[:max_chars]
            result["content_status"] = "full_text"
        elif text:
            result["content"] = text[:max_chars]
    except requests.RequestException as exc:
        logger.debug("Fetch failed for %s: %s", url, exc)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unexpected fetch error for %s: %s", url, exc)
    return result


# --------------------------------------------------------------------------- pipeline
def _pre_score(hit: SearchHit) -> float:
    domain = _domain(hit.url)
    return 0.6 * credibility_score(domain) + 0.4 * relevance_score("", [hit.query], hit.title + " " + hit.snippet)


def build_candidates(
    topic: str,
    queries: list[str],
    settings: Settings,
    exclude_urls: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Search → pre-rank → fetch/extract concurrently → score → return candidates."""
    hits = search_many(queries, settings.results_per_query, settings.search_workers)
    excluded = {_url_key(u) for u in exclude_urls if u}
    hits = [h for h in hits if _url_key(h.url) not in excluded]
    if not hits:
        return []

    # Keep the most promising pages so fetching stays fast.
    hits.sort(key=_pre_score, reverse=True)
    to_fetch = hits[: max(settings.max_sources * 2, 12)]

    extracted: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=settings.fetch_workers) as pool:
        futures = {
            pool.submit(fetch_page, hit.url, settings.fetch_timeout, settings.max_content_chars): hit
            for hit in to_fetch
        }
        for future in as_completed(futures):
            hit = futures[future]
            try:
                data = future.result()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Extraction failed for %s: %s", hit.url, exc)
                continue
            extracted[hit.url] = data

    candidates: list[dict[str, Any]] = []
    for hit in to_fetch:
        data = extracted.get(hit.url, {})
        domain = _domain(hit.url)
        if any(domain == blocked or domain.endswith("." + blocked) for blocked in _BLOCKED_DOMAINS):
            continue

        content = data.get("content", "")
        status = data.get("content_status", "snippet_only")
        title = data.get("title") or hit.title
        snippet = hit.snippet or content[:280]

        relevance = relevance_score(topic, queries, f"{title} {snippet} {content[:2500]}")
        credibility = credibility_score(domain)
        quality = min(1.0, len(content) / 4000) if status == "full_text" else 0.1
        score = 0.35 * credibility + 0.35 * relevance + 0.30 * quality

        # A snippet-only result with a token snippet carries no usable evidence.
        if status != "full_text" and len(snippet) < 100:
            continue
        if not title or (relevance < settings.min_relevance and credibility < 0.7):
            continue

        candidates.append(
            {
                "title": title,
                "url": hit.url,
                "snippet": snippet[:600],
                "content": content,
                "content_status": status,
                "authors": data.get("authors", ""),
                "year": data.get("year", ""),
                "venue": data.get("venue", ""),
                "doi": data.get("doi", "") or _extract_doi("", hit.url),
                "domain": domain,
                "credibility": credibility,
                "relevance": relevance,
                "score": score,
                "queries": [hit.query],
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Merge duplicate pages (same URL, or the same paper behind a PDF/landing
    # page pair), then cap the result.
    merged: list[dict[str, Any]] = []
    for candidate in candidates:
        match = next(
            (
                existing
                for existing in merged
                if _url_key(existing["url"]) == _url_key(candidate["url"])
                or _titles_match(existing["title"], candidate["title"])
            ),
            None,
        )
        if match is None:
            merged.append(candidate)
            continue
        for query in candidate["queries"]:
            if query not in match["queries"]:
                match["queries"].append(query)
        if len(candidate.get("content") or "") > len(match.get("content") or ""):
            candidate["queries"] = match["queries"]
            merged[merged.index(match)] = candidate

    return merged[: settings.max_sources]
