"""The query flow as a LangGraph StateGraph (one node per box in the diagrams, conditional edges for the diamonds).
Nodes emit SSE-ready events with the stream writer; QueryService consumes them with stream_mode="custom".
Events: blocked | start | token | replace | citations | done"""
from __future__ import annotations
import asyncio, time
from dataclasses import dataclass
from typing import Any, TypedDict

import numpy as np
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter

from utils import SemanticCache, scope_key,get_settings,get_logger,Timer
from ragservices.guardrails_service import SAFE_REFUSAL, InputGuard, LiveSanitizer, OutputGuard
from ragservices.graph_prompt_service import ANSWER_PROMPT, REWRITE_PROMPT, SYSTEM_PROMPT, build_context
from ragservices.repo_service import Repo
from ragservices.rerank_service import Reranker
from ragservices.graph_retrieval_service import HybridRetriever
from modelclass import ChatNotFound, Vec, QuotaExceeded,State
from ragservices.tracing_service import Tracing


log = get_logger("rag.graph")
Settings = get_settings()

@dataclass
class Deps:
    repo: Repo
    cache: SemanticCache
    embeddings: Any            # LangChain Embeddings (aembed_query)
    retriever: HybridRetriever
    reranker: Reranker
    answer_llm: Runnable       # ChatAnthropic.with_fallbacks([...])
    rewrite_llm: Runnable
    tracing: Tracing


def _text(chunk) -> str:
    c = chunk.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def _cites(id_map: dict[str, Document], ids) -> list[dict]:
    out = []
    for i in ids:
        m = id_map[i].metadata
        out.append({"id": i, "doc_id": m.get("doc_id"), "chunk_id": m.get("chunk_id"), "title": m.get("title"),
                    "page": m.get("page"), "url": m.get("source_url")})
    return out


def _sources_only(id_map: dict[str, Document]) -> str:
    lines = ["The answer service is busy right now. These are the most relevant sources:"]
    lines += [f"- [{cid}] {d.metadata.get('title') or d.metadata.get('doc_id')}" for cid, d in id_map.items()]
    return "\n".join(lines)


def _note(st: State, **kw) -> dict:
    return {**st.get("notes", {}), **kw}

def needs_rewrite(msgs, q):
    if not msgs:                      # first turn: nothing to resolve
        return False
    words = q.lower().split()
    followup_markers = {"it", "that", "this", "they", "them", "those", "he", "she",
                        "also", "else", "more", "why", "how", "what about"}
    return len(words) < 8 or any(w in followup_markers for w in words)
def build_graph(d: Deps):
    log.info("Inside the build graph in graph_service")
    s = get_settings()
    in_guard, out_guard = InputGuard(s), OutputGuard(s)
    log.info("Prepare in_guard and out_guard")
    # semaphore is a mechanism used to control concurrent access to a resource.
    slots = asyncio.Semaphore(s.max_concurrent_llm_per_pod)          # per-pod backpressure
    rewrite_chain = REWRITE_PROMPT | d.rewrite_llm | StrOutputParser()
    log.info("Prepare rewrite_chain")
    def static_tokens(text: str, writer: StreamWriter):
        log.info("Inside build graph in static_tokens")
        for i in range(0, len(text), s.stream_chunk_chars):
            writer({"type": "token", "text": text[i:i + s.stream_chunk_chars]})

    # 1. check chat owner + quota -------------------------------------------------------------
    async def load_chat(st: State) -> dict:
        log.info("Inside the load_chat graph in graph_service")
        timer = Timer()
        timer.start()
        p = st["principal"]

        history, (q_used, tok_used) = await asyncio.gather(
            d.repo.get_history(st["chat_id"], p.tenant_id, p.user_id, turns=3),
            d.repo.get_usage_today(p.tenant_id))
        if history is None:
            raise ChatNotFound(st["chat_id"])
        if ((s.daily_query_quota and q_used >= s.daily_query_quota) or
                (s.daily_token_quota and tok_used >= s.daily_token_quota)):
            raise QuotaExceeded(p.tenant_id)
        timer.end()
        log.info("load_chat total time: %s", timer)
        return {"history": history}

    # 2. input guardrails -> Blocked? ----------------------------------------------------------
    async def input_guard(st: State, writer: StreamWriter) -> dict:
        log.info("Inside the input_guard  in graph_service")
        timer = Timer()

        timer.start()
        p = st["principal"]
        r = in_guard.check(st["question"])
        if r.blocked:
            log.warning("security_event", extra={"reason": r.reason, "tenant": p.tenant_id,
                                                 "user": p.user_id, "request_id": p.request_id})
            writer({"type": "blocked", "status": 400, "message": SAFE_REFUSAL})
            return {"blocked": True}
        writer({"type": "start", "message_id": st["message_id"]})
        timer.end()
        log.info("input_guard total time: %s", timer)
        return {"blocked": False, "question": r.text, "notes": _note(st, pii_masked=r.pii_found)}

    # 3. semantic cache lookup -----------------------------------------------------------------
    async def cache_lookup(st: State) -> dict:
        log.info("Inside the cache_lookup  in graph_service")
        timer = Timer()

        timer.start()
        p = st["principal"]
        if not (s.cache_enabled and (not st["history"] or s.cache_followups)):
            return {"cacheable": False}
        qvec = np.asarray(await d.embeddings.aembed_query(st["question"]), dtype=np.float32)
        tenant_tag, scope_tag = scope_key(p.tenant_id, p.acl_principals)
        try:
            hit = await d.cache.get(tenant_tag, scope_tag, qvec)
        except Exception:
            log.warning("cache lookup failed; continuing", exc_info=True)
            hit = None
        if hit:
            return {"qvec": Vec(qvec), "cache_hit": True, "cacheable": False,
                    "answer": hit.answer, "citations": hit.citations}
        timer.end()
        log.info("cache_lookup total time: %s", timer)
        return {"qvec": Vec(qvec), "cacheable": True}

    # 4. query rewrite (last 3 turns, small model) ----------------------------------------------
    async def rewrite(st: State, config: RunnableConfig) -> dict:
        log.info("Inside the rewrite  in graph_service")
        timer = Timer()

        timer.start()
        q = st["question"]
        if not st["history"]:
            return {"query": q}
        msgs = [(HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"][:500])
                for m in st["history"][-6:]]
        try:
            out = (await rewrite_chain.ainvoke({"history": msgs, "question": q}, config)).strip().strip('"') #if needs_rewrite(msgs, q) else q
            timer.end()
            log.info("rewrite total time: %s", timer)
            return {"query": out if 3 <= len(out) <= 500 else q}
        except Exception:
            return {"query": q}

    # 5. hybrid retrieval ----------------------------------------------------------------------
    async def retrieve(st: State) -> dict:
        log.info("Inside the retrieve  in graph_service")
        timer = Timer()

        timer.start()
        query, qv = st["query"], st.get("qvec")
        if qv is not None and query == st["question"]:
            vec = qv.arr
        else:
            vec = np.asarray(await d.embeddings.aembed_query(query), dtype=np.float32)
        docs = await d.retriever.hybrid_search(query, vec, st["principal"])
        log.info("Inside the retrieve  in graph_service get doc sucessfully docs : {}".format(len(docs)))
        timer.end()
        log.info("retrieve total time: %s", timer)

        return {"docs": docs, "relevant": d.retriever.is_relevant(docs) }

    async def no_answer(st: State) -> dict:
        log.info("Inside the no_answer  in graph_service")

        return {"answer": Settings.NO_ANSWER, "no_results": True, "cacheable": False, "citations": []}

    # 6. rerank + build prompt -----------------------------------------------------------------
    async def rerank(st: State) -> dict:
        log.info("Inside the rerank  in graph_service")
        timer = Timer()

        timer.start()
        top, ok = await d.reranker.rerank(st["query"], st["docs"])
        timer.end()
        log.info("rerank total time: %s", timer)

        return {"top_docs": top, "notes": _note(st, reranked=ok)}

    async def build_prompt(st: State) -> dict:
        log.info("Inside the build_prompt  in graph_service")
        timer = Timer()

        timer.start()
        ctx, id_map = build_context(st["question"], st["top_docs"], s)
        value = await ANSWER_PROMPT.ainvoke({"context": ctx, "question": st["question"]})
        timer.end()
        log.info("cache_lookup total time: %s", timer)

        return {"prompt_msgs": value.to_messages(), "id_map": id_map,
                "prompt_chars": len(SYSTEM_PROMPT) + len(ctx) + len(st["question"])}

    # 7. LLM stream (live) ---------------------------------------------------------------------
    async def generate(st: State, config: RunnableConfig, writer: StreamWriter) -> dict:
        log.info("Inside the generate  in graph_service")
        t0 = time.perf_counter()
        t_acquired = t_first = None
        n_chunks = 0
        timer = Timer()
        timer.start()
        id_map = st["id_map"]
        san = LiveSanitizer({m["source_url"] for m in (x.metadata for x in id_map.values()) if m.get("source_url")})
        sent, raw, agg, broken, acquired = [], [], None, False, False
        notes = dict(st.get("notes", {}))
        try:
            await asyncio.wait_for(slots.acquire(), timeout=s.llm_queue_wait_s)
            acquired = True
        except asyncio.TimeoutError:
            broken, notes["shed_load"] = True, True

        if acquired:
            try:
                async with asyncio.timeout(s.llm_total_timeout_s):
                    # pass `config` so LangSmith nests the LLM run under this node
                    async for chunk in d.answer_llm.astream(st["prompt_msgs"], config):
                        agg = chunk if agg is None else agg + chunk
                        delta = _text(chunk)
                        if t_first is None:
                            t_first = time.perf_counter()
                        n_chunks += 1
                        if not delta:
                            continue
                        raw.append(delta)
                        out = san.feed(delta)
                        if out:
                            sent.append(out)
                            writer({"type": "token", "text": out})
            except Exception as e:            # all models failed, or failed mid-stream, or timed out
                broken, notes["llm_error"] = True, repr(e)
            finally:
                slots.release()               # (cancellation on client disconnect also lands here)

        if broken:                            # degraded mode = sources only
            text = _sources_only(id_map)
            if sent:
                writer({"type": "replace", "text": text})
            else:
                static_tokens(text, writer)
            return {"degraded": True, "cacheable": False, "answer": text, "raw": "", "streamed": text,
                    "citations": _cites(id_map, id_map), "notes": notes}

        tail = san.flush()
        if tail:
            sent.append(tail)
            writer({"type": "token", "text": tail})
        meta = (getattr(agg, "usage_metadata", None) or {}) if agg is not None else {}
        model = ((getattr(agg, "response_metadata", None) or {}).get("model_name", "")) if agg is not None else ""
        notes["used_fallback"] = bool(model) and model != s.llm_primary_model
        timer.end()
        log.info("generate total time: %s", timer)
        t_end = time.perf_counter()
        log.info(
            "gen: queue=%.2fs ttft=%.2fs stream=%.2fs chunks=%d in_tok=%s out_tok=%s",
            (t_acquired or t0) - t0,
            (t_first or t_end) - (t_acquired or t0),
            t_end - (t_first or t_end),
            n_chunks, meta.get("input_tokens"), meta.get("output_tokens"),
        )
        return {"raw": "".join(raw), "streamed": "".join(sent), "model": model, "notes": notes,
                "usage": {"input_tokens": meta.get("input_tokens", 0), "output_tokens": meta.get("output_tokens", 0)}}

    # 8. output guardrails -> Passes? ----------------------------------------------------------
    async def output_guard(st: State, writer: StreamWriter) -> dict:
        log.info("Inside the output_guard  in graph_service")
        timer = Timer()

        timer.start()
        if st.get("degraded"):
            return {"passed": True}
        id_map = st["id_map"]
        out = out_guard.check(st["raw"], list(id_map.values()), id_map)
        if not out.ok:
            return {"passed": False, "flagged": True, "status": "output_blocked", "cacheable": False,
                    "notes": _note(st, output_reasons=out.reasons)}
        if out.text != st["streamed"]:
            writer({"type": "replace", "text": out.text})
        timer.end()
        log.info("output_guard total time: %s", timer)

        return {"passed": True, "answer": out.text, "citations": _cites(id_map, out.cited_ids)}

    async def replace_unsafe(st: State, writer: StreamWriter) -> dict:
        log.warning("output_flagged", extra={"request_id": st["principal"].request_id,
                                             "reasons": st.get("notes", {}).get("output_reasons")})
        writer({"type": "replace", "text": Settings.OUTPUT_BLOCKED})
        return {"answer": Settings.OUTPUT_BLOCKED, "citations": []}

    async def stream_static(st: State, writer: StreamWriter) -> dict:      # cache hit / no results
        log.info("Inside the stream_static  in graph_service")

        static_tokens(st["answer"], writer)
        return {}

    # 9. save message, write cache, record usage, flag trace, DONE -------------------------------
    async def finalize(st: State, writer: StreamWriter) -> dict:
        log.info("Inside the finalize  in graph_service")
        timer = Timer()

        timer.start()
        p = st["principal"]
        u = st.get("usage", {})
        cost = (u.get("input_tokens", 0) * s.price_in_per_mtok + u.get("output_tokens", 0) * s.price_out_per_mtok) / 1e6
        status = st.get("status", "ok")
        try:
            await d.repo.save_exchange(
                chat_id=st["chat_id"], tenant_id=p.tenant_id, user_id=p.user_id,
                question=st["question"], answer=st["answer"], citations=st.get("citations", []),
                input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0), cost_usd=cost,
                latency_ms=int((time.perf_counter() - st["started_at"]) * 1000), cache_hit=st.get("cache_hit", False),
                degraded=st.get("degraded", False), flagged=st.get("flagged", False), status=status,
                prompt_version=Settings.PROMPT_VERSION, model=st.get("model", ""),
                trace={"langsmith_run_id": st["message_id"], "request_id": p.request_id, "notes": st.get("notes", {})})
            if (st.get("cacheable") and status == "ok" and not st.get("flagged") and not st.get("degraded")
                    and not st.get("no_results") and st.get("citations") and st.get("qvec")):
                t, sc = scope_key(p.tenant_id, p.acl_principals)
                await d.cache.put(t, sc, st["qvec"].arr, st["answer"], st["citations"])
        except Exception:
            log.exception("finalize failed", extra={"request_id": p.request_id})
        if st.get("flagged") or st.get("degraded"):                         # "flag trace for review"
            await d.tracing.feedback(st["message_id"], "needs_review", 1.0,
                                     ",".join(st.get("notes", {}).get("output_reasons", [])) or "degraded")
        writer({"type": "citations", "items": st.get("citations", [])})
        writer({"type": "done", "message_id": st["message_id"], "cache_hit": st.get("cache_hit", False),
                "degraded": st.get("degraded", False), "flagged": st.get("flagged", False)})
        timer.end()
        log.info("finalize total time: %s", timer)

        return {"finalized": True}

    # ------------------------------------------------------------------ wiring (mirrors the diagram)
    g = StateGraph(State)
    for fn in (load_chat, input_guard, cache_lookup, rewrite, retrieve, no_answer, rerank, build_prompt,
               generate, output_guard, replace_unsafe, stream_static, finalize):
        g.add_node(fn.__name__, fn)

    g.add_edge(START, "load_chat")
    g.add_edge("load_chat", "input_guard")
    g.add_conditional_edges("input_guard", lambda st: "blocked" if st.get("blocked") else "ok",
                            {"blocked": END, "ok": "cache_lookup"})
    g.add_conditional_edges("cache_lookup", lambda st: "hit" if st.get("cache_hit") else "miss",
                            {"hit": "stream_static", "miss": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("retrieve", lambda st: "yes" if st.get("relevant") else "no",
                            {"yes": "rerank", "no": "no_answer"})
    g.add_edge("no_answer", "stream_static")
    g.add_edge("rerank", "build_prompt")
    g.add_edge("build_prompt", "generate")
    g.add_edge("generate", "output_guard")
    g.add_conditional_edges("output_guard", lambda st: "pass" if st.get("passed") else "fail",
                            {"pass": "finalize", "fail": "replace_unsafe"})
    g.add_edge("replace_unsafe", "finalize")
    g.add_edge("stream_static", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
