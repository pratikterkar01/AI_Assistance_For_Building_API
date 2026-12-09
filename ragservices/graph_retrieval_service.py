"""Hybrid retrieval: BM25 + vector in parallel, RRF merge, tenant + document-ACL filters INSIDE each query.
Custom on purpose (ACL-in-query + per-leg scores for the relevance gate); traced to LangSmith as a retriever run."""
from __future__ import annotations
import asyncio
import numpy as np
import re
import zlib
import torch
from langchain_core.documents import Document
from langsmith import traceable
from qdrant_client import QdrantClient, models
from utils import get_settings,get_logger
from utils import Principal
from sentence_transformers import  SentenceTransformer

logger = get_logger(__name__)
Settings = get_settings()
SRC = ["chunk_id", "doc_id", "title", "text", "source_url", "page"]
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*")  # keeps 6.5.1, kW/m2, ECBC-2017 as one word
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def index_mapping(dim: int) -> dict:
    return {"settings": {"index": {"knn": True}},
            "mappings": {"properties": {
                "tenant_id": {"type": "keyword"}, "acl": {"type": "keyword"}, "status": {"type": "keyword"},
                "chunk_id": {"type": "keyword"}, "doc_id": {"type": "keyword"},
                "title": {"type": "text"}, "text": {"type": "text"},
                "source_url": {"type": "keyword"}, "page": {"type": "integer"},
                "embedding": {"type": "knn_vector", "dimension": dim,
                              "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"}}}}}


def rrf_merge(lists: list[list[Document]], k: int = 60, top: int = 50) -> list[Document]:
    merged: dict[str, Document] = {}
    for lst in lists:
        for rank, d in enumerate(lst):
            cid = d.metadata["chunk_id"]
            m = merged.setdefault(cid, d)
            m.metadata["bm25"] = max(m.metadata.get("bm25", 0.0), d.metadata.get("bm25", 0.0))
            m.metadata["vec"] = max(m.metadata.get("vec", 0.0), d.metadata.get("vec", 0.0))
            m.metadata["rrf"] = m.metadata.get("rrf", 0.0) + 1.0 / (k + rank + 1)
    return sorted(merged.values(), key=lambda d: d.metadata["rrf"], reverse=True)[:top]


def _trace_in(i: dict) -> dict:                       # keep vectors / principals out of LangSmith
    p = i.get("principal")
    return {"query": i.get("query"), "tenant_id": getattr(p, "tenant_id", None)}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]

def token_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF  # stable across runs and machines

class HybridRetriever:
    def __init__(self, client: QdrantClient, s: Settings):
        self.vectorDBClient, self.s = client, s
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)  # keep VRAM for the LLM


    @staticmethod
    def _filter(p: Principal) -> list[dict]:
        return models.Filter(must=[
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=p.tenant_id)),
            models.FieldCondition(key="status", match=models.MatchValue(value="active")),
            models.FieldCondition(key="acl", match=models.MatchAny(any=p.acl_principals)),  # ['public', 'user:2', ...]
        ])         # document-level ACL

    @staticmethod
    def _docs(resp, score_key: str, dedupe: bool = True) -> list[Document]:
        out, seen = [], set()
        for pt in resp.points:
            payload = pt.payload or {}
            text = payload.get("page_content")
            if not text:
                continue  # skip empty/malformed points instead of crashing

            meta = payload.get("metadata") or {}

            if dedupe:
                key = (meta.get("source"), meta.get("page"), text)
                if key in seen:
                    continue
                seen.add(key)

            out.append(Document(
                page_content=text,
                metadata={
                    "chunk_id": str(pt.id),
                    "doc_id": meta.get("source", ""),  # e.g. ECBC_2024.pdf
                    "title": meta.get("heading", ""),  # section path
                    "source_url": meta.get("source_url"),  # not stored; stays None
                    "page": meta.get("page"),
                    "content_type": meta.get("content_type"),
                    score_key: float(pt.score),
                },
            ))
        return out

    async def _bm25(self, q: str, p: Principal) -> list[Document]:
        body = {"size": self.s.retrieval_top_n, "_source": SRC,
                "query": {"bool": {"must": [{"match": {"text": {"query": q}}}], "filter": self._filter(p)}}}
        return self._docs(await self.vectorDBClient.search(index=self.s.opensearch_index, body=body,
                                               request_timeout=self.s.retrieval_timeout_s), "bm25")

    async def _vector(self, v: np.ndarray, p: Principal) -> list[Document]:
        n = self.s.retrieval_top_n
        body = {"size": n, "_source": SRC,
                "query": {"knn": {"embedding": {"vector": v.tolist(), "k": n,
                                                "filter": {"bool": {"filter": self._filter(p)}}}}}}
        return self._docs(await self.vectorDBClient.search(index=self.s.opensearch_index, body=body,
                                               request_timeout=self.s.retrieval_timeout_s), "vec")

    @traceable(run_type="retriever", name="hybrid_retrieval", process_inputs=_trace_in)
    async def search(self, query: str, qvec: np.ndarray, principal: Principal) -> list[Document]:
        logger.info("Inside the search method in graph retrieval service")
        res = await asyncio.gather(self._bm25(query, principal), self._vector(qvec, principal),
                                   return_exceptions=True)
        lists = []
        for name, r in zip(("bm25", "vector"), res):
            if isinstance(r, Exception):
                logger.warning("retrieval leg failed", extra={"leg": name, "err": repr(r)})   # one leg may fail
            else:
                lists.append(r)
        if not lists:
            raise RuntimeError("both retrieval legs failed")
        return rrf_merge(lists, top=self.s.retrieval_top_n)

    def is_relevant(self, docs: list[Document]) -> bool:
        return any(d.metadata.get("vec", 0) >= self.s.min_vector_score or
                   d.metadata.get("bm25", 0) >= self.s.min_bm25_score for d in docs)

    @traceable(run_type="retriever", name="hybrid_retrieval", process_inputs=_trace_in)
    async def hybrid_search(self, query: str,qvec: np.ndarray, principal: Principal) -> list[Document]:
        logger.info("Inside the hybrid_search method in graph retrieval service")
        flt = self._filter(principal)

        # Dense query vector (encode is sync/CPU-bound -> run in a thread)
        dense_vec = self.embedder.encode(query, normalize_embeddings=True).tolist()

        logger.debug("Dense vector created | query=%r", query[:100])

        prefetch = [
            models.Prefetch(
                query=dense_vec,
                using=Settings.DENSE,
                limit=Settings.DENSE_TOP_K
            )
        ]

        # Sparse (BM25) query vector
        sparse = self.encode_query(query)
        if sparse is not None:
            logger.debug("Sparse vector created | query=%r", query[:100])
            prefetch.append(
                models.Prefetch(
                    query=sparse,  # models.SparseVector(indices=..., values=...)
                    using=Settings.SPARSE,
                    limit=Settings.BM25_TOP_K,
                    filter=flt,
                )
            )
        else:
            logger.info("No sparse terms, using dense-only | query=%r", query[:100])

        resp = self.vectorDBClient.query_points(
            collection_name=self.s.QDRANT_COLLECTION,
            prefetch=prefetch,
            query=models.RrfQuery(rrf=models.Rrf(k=Settings.RRF_K)),
            limit=Settings.RERANK_POOL,
            with_payload=True,
            timeout=int(self.s.retrieval_timeout_s),
        )
        logger.info( "sucessfully retrive the result chunks len ")
        return self._docs(resp, "hybrid")

    def encode_query(self,text: str) -> models.SparseVector | None:
        # Guard against None / non-string / whitespace-only input
        if not isinstance(text, str) or not text.strip():
            logger.warning("encode_query() got empty or invalid text: %r", text)
            return None

        try:
            # dict.fromkeys removes duplicate terms while preserving order,
            # so each term appears once in the sparse vector
            terms = list(dict.fromkeys(tokenize(text)))

            # Nothing left after tokenization (e.g. only stopwords/punctuation)
            if not terms:
                logger.warning("No tokens produced for query: %r", text[:100])
                return None

            # Map each term to its integer index in the sparse vector space
            indices = [token_id(t) for t in terms]

            logger.debug("encode_query | terms=%d query=%r", len(terms), text[:100])

            return models.SparseVector(
                indices=indices,
                values=[1.0] * len(terms),  # binary weight per unique term
            )

        except Exception:
            # Logs message + full traceback; re-raise so the caller knows encoding failed
            logger.exception("Sparse query encoding failed | query=%r", text[:100])
            raise



