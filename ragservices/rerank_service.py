from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from langchain_core.documents import Document
from langsmith import traceable
from ragservices import llm_factory
from utils import get_settings

Settings = get_settings()
class Reranker:
    """LangChain's HuggingFaceCrossEncoder with a hard time budget; on timeout keep RRF order.
    NOTE: 50 pairs in 100 ms needs a GPU / ONNX / hosted reranker."""

    def __init__(self, s: Settings, workers: int = 2):
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder
        self.s = s
        self.model = llm_factory.build_embeddings(s.RERANKER_NAME,"reranker")
        self.pool = ThreadPoolExecutor(max_workers=workers)

    @traceable(run_type="chain", name="rerank",
               process_inputs=lambda i: {"query": i.get("query"), "n_docs": len(i.get("docs", []))})
    async def rerank(self, query: str, docs: list[Document]) -> tuple[list[Document], bool]:
        loop = asyncio.get_running_loop()
        pairs = [(query, d.page_content) for d in docs]
        fut = loop.run_in_executor(self.pool, self.model.score, pairs)
        try:
            scores = await asyncio.wait_for(fut, timeout=self.s.rerank_budget_ms / 1000)
        except asyncio.TimeoutError:
            return docs[: self.s.FINAL_TOP_K], False
        for d, sc in zip(docs, scores):
            d.metadata["rerank"] = float(sc)
        return sorted(docs, key=lambda d: d.metadata["rerank"], reverse=True)[: self.s.FINAL_TOP_K], True
