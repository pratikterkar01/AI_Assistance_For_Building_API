"""LangSmith setup: sampling, PII masking / hiding, tracer callback, feedback on flagged runs."""
from __future__ import annotations
import asyncio, logging, os
from uuid import UUID

from utils import get_settings,get_logger

log = get_logger(__name__)
Settings = get_settings()
PII_RULES = [
    {"pattern": r"[\w.+-]+@[\w-]+\.[\w.-]+", "replace": "<email>"},
    {"pattern": r"(?<!\d)[2-9]\d{3}\s?\d{4}\s?\d{4}(?!\d)", "replace": "<aadhaar>"},
    {"pattern": r"\b[A-Z]{5}\d{4}[A-Z]\b", "replace": "<pan>"},
    {"pattern": r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)", "replace": "<phone>"},
]


class Tracing:
    def __init__(self, s: Settings):
        self.enabled = bool(s.langsmith_tracing and s.langsmith_api_key)
        self.client = self.tracer = None
        os.environ["LANGSMITH_TRACING"] = "true" if self.enabled else "false"   # stale env must not trace
        if not self.enabled:
            return
        os.environ["LANGSMITH_TRACING_SAMPLING_RATE"] = str(s.langsmith_sampling_rate)
        from langsmith import Client
        from langsmith.anonymizer import create_anonymizer
        from langchain_core.tracers.langchain import LangChainTracer

        kw: dict = {"api_key": s.langsmith_api_key}
        if s.langsmith_endpoint:
            kw["api_url"] = s.langsmith_endpoint
        if s.langsmith_mode == "metadata_only":            # timings, tokens, graph shape; no content
            kw.update(hide_inputs=lambda x: {}, hide_outputs=lambda x: {})
        elif s.langsmith_mode == "masked":
            kw["anonymizer"] = create_anonymizer(PII_RULES)
        self.client = Client(**kw)
        self.tracer = LangChainTracer(client=self.client, project_name=s.langsmith_project)

    def callbacks(self) -> list:
        return [self.tracer] if self.tracer else []

    async def feedback(self, run_id: str, key: str, score: float, comment: str = "") -> None:
        """Attach a score to the trace (e.g. flagged=1 -> filter in LangSmith / send to an annotation queue)."""
        if not self.client:
            return
        try:
            await asyncio.to_thread(self.client.create_feedback, UUID(run_id), key, score=score, comment=comment)
        except Exception:
            log.warning("langsmith feedback failed", exc_info=True)
