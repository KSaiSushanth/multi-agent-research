"""Multi-Agent Research System package."""

from .pipeline import PipelineError, ResearchPipeline, run_pipeline
from .report import build_json_report, build_json_text, finalize_report
from .sharing_layer import InformationSharingLayer, Source

__all__ = [
    "InformationSharingLayer",
    "PipelineError",
    "ResearchPipeline",
    "Source",
    "build_json_report",
    "build_json_text",
    "finalize_report",
    "run_pipeline",
]

__version__ = "1.0.0"
