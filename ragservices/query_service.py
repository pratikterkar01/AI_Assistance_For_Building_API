"""QueryService: runs the graph, yields SSE events, and handles client disconnects.
Same interface as before:  async for ev in service.run(req, principal, chat_id)."""
from __future__ import annotations
import asyncio,  time, uuid
from typing import AsyncIterator
from utils import  get_logger,get_settings
from ragservices.graph_service import build_graph, Deps
from modelclass.principal_model import Principal,ChatNotFound, QueryRequest, QuotaExceeded
log = get_logger(__name__)
_bg: set[asyncio.Task] = set()
Settings = get_settings()

def _payload(chunk) -> dict:
    """Handles both stream formats (v1: payload, v2: {"type": "custom", "data": payload})."""
    if isinstance(chunk, dict) and chunk.get("type") == "custom" and "data" in chunk:
        return chunk["data"]
    return chunk


class QueryService:
    def __init__(self, deps: Deps):
        self.d, self.s = deps, Settings
        self.graph = build_graph(deps)

    async def aclose(self):
        await self.deps.retriever.client.close()  # qdrant
        await self.deps.cache.redis.aclose()
    async def run(self, req: QueryRequest, p: Principal, chat_id: str) -> AsyncIterator[dict]:
        run_id = uuid.uuid4()                       # = LangSmith root run id = message id (trace <-> db row)
        message_id = str(run_id)
        t0 = time.perf_counter()
        inputs = {"principal": p, "chat_id": chat_id, "question": req.content, "message_id": message_id,
                  "started_at": t0}
        config = {"run_id": run_id, "run_name": "rag_query",
                  "tags": [f"tenant:{p.tenant_id}", Settings.PROMPT_VERSION],
                  "metadata": {"tenant_id": p.tenant_id, "user_id": p.user_id, "chat_id": chat_id,
                               "request_id": p.request_id, "prompt_version": Settings.PROMPT_VERSION},
                  "callbacks": self.d.tracing.callbacks(), "recursion_limit": 40}

        shown, started, finalized, blocked, status = "", False, False, False, "error"
        stream = self.graph.astream(inputs, config, stream_mode="custom")
        try:
            async for chunk in stream:
                ev = _payload(chunk)
                t = ev["type"]
                if t == "start":
                    started = True
                elif t == "token":
                    shown += ev["text"]
                elif t == "replace":
                    shown = ev["text"]
                elif t == "blocked":
                    blocked = True
                elif t == "done":
                    finalized = True
                yield ev
        except (asyncio.CancelledError, GeneratorExit):      # user stopped / disconnected
            status = "client_disconnected"
            raise
        except (ChatNotFound, QuotaExceeded):
            raise
        except Exception:
            log.exception("graph failed", extra={"request_id": p.request_id})
            status, shown = "error", "Something went wrong. Please try again."
            yield {"type": "replace", "text": shown}
            yield {"type": "done", "message_id": message_id, "error": True}
        finally:
            try:
                await stream.aclose()                        # cancels the in-flight LLM stream
            except BaseException:
                pass
            if started and not blocked and not finalized:    # finalize node never ran: save what was shown
                task = asyncio.create_task(self._save_partial(p, chat_id, message_id, req.content, shown,
                                                              status, t0))
                _bg.add(task)
                task.add_done_callback(_bg.discard)

    async def _save_partial(self, p, chat_id, message_id, question, shown, status, t0):
        try:
            out_tok = int(len(shown) / self.s.chars_per_token)
            in_tok = self.s.input_token_budget if shown else 0       # rough: prompt is built to this budget
            cost = (in_tok * self.s.price_in_per_mtok + out_tok * self.s.price_out_per_mtok) / 1e6
            await self.d.repo.save_exchange(
                chat_id=chat_id, tenant_id=p.tenant_id, user_id=p.user_id, message_id=message_id,
                question=question, answer=shown, citations=[], input_tokens=in_tok, output_tokens=out_tok,
                cost_usd=cost, latency_ms=int((time.perf_counter() - t0) * 1000), cache_hit=False,
                degraded=False, flagged=status == "error", status=status, prompt_version=Settings.PROMPT_VERSION,
                model="", trace={"langsmith_run_id": message_id, "request_id": p.request_id,
                                 "notes": {"tokens_estimated": True}})
        except Exception:
            log.exception("partial save failed", extra={"request_id": p.request_id})
