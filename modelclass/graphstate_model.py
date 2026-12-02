import numpy as np
from typing import Any, TypedDict
from modelclass import Principal
from langchain_core.documents import Document
from langchain_core.messages import  BaseMessage




class Vec:
    """numpy vector that prints short, so LangSmith traces don't fill up with 384 floats per step."""
    def __init__(self, arr: np.ndarray): self.arr = arr
    def __repr__(self): return f"<vec dim={len(self.arr)}>"

class State(TypedDict, total=False):
    # inputs
    principal: Principal
    chat_id: str
    message_id: str
    question: str
    started_at: float
    # flow
    history: list[dict]
    blocked: bool
    pii: list[str]
    qvec: Vec
    cacheable: bool
    cache_hit: bool
    query: str
    docs: list[Document]
    relevant: bool
    top_docs: list[Document]
    prompt_msgs: list[BaseMessage]
    prompt_chars: int
    id_map: dict[str, Document]
    raw: str
    streamed: str
    usage: dict
    model: str
    # result
    answer: str
    citations: list[dict]
    passed: bool
    degraded: bool
    flagged: bool
    no_results: bool
    status: str
    notes: dict
    finalized: bool

