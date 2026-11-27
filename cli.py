"""Headless runner for the Multi-Agent Research System.

Usage:
    python cli.py "Impact of remote work on employee productivity"
    python cli.py "topic" --out reports --quiet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import settings
from research_system.llm import build_llm
from research_system.pipeline import PipelineError, ResearchPipeline
from research_system.report import build_json_text, slugify
from research_system.sharing_layer import InformationSharingLayer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the multi-agent research pipeline headlessly.")
    parser.add_argument("topic", help="Research topic to investigate")
    parser.add_argument("--out", default="reports", help="Output directory (default: reports)")
    parser.add_argument("--quiet", action="store_true", help="Only print the final summary")
    args = parser.parse_args(argv)

    cfg = settings
    if not cfg.is_configured:
        env_name = "GEMINI_API_KEY" if cfg.uses_gemini else "GROQ_API_KEY"
        print(f"ERROR: {env_name} is not set. Copy .env.example to .env and add your key.")
        return 2

    def on_event(event: dict) -> None:
        if not args.quiet:
            print(f"[{event['stage']:<20}] {event['message']}")

    layer = InformationSharingLayer(on_event=on_event)
    pipeline = ResearchPipeline(layer, settings=cfg, on_event=on_event)

    try:
        build_llm(cfg)
        pipeline.run(args.topic)
    except PipelineError as exc:
        print(f"ERROR: {exc}")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify(layer.report.get("title") or args.topic)
    md_path = out_dir / f"{slug}.md"
    json_path = out_dir / f"{slug}.json"
    md_path.write_text(layer.report["markdown"], encoding="utf-8")
    json_path.write_text(build_json_text(layer, cfg), encoding="utf-8")

    print()
    print(f"Title   : {layer.report.get('title')}")
    print(f"Provider: {cfg.provider_label} ({cfg.active_model})")
    print(f"Sources : {len(layer.all_sources())} ({sum(1 for s in layer.all_sources() if s.has_full_text)} full text)")
    print(f"Review  : {layer.review.get('verdict')} ({layer.review.get('confidence')})")
    print(f"Runtime : {layer.timings.get('total', 0):.1f}s")
    print(f"Report  : {md_path}")
    print(f"JSON    : {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
