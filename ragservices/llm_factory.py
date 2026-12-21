"""LangChain model factories. Replaces the hand-written LLM gateway:
  retries with backoff + jitter -> Anthropic SDK (max_retries), fallback model -> Runnable.with_fallbacks,
  timeouts -> `timeout` + asyncio.timeout in the graph node."""
from __future__ import annotations
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from utils import get_settings,get_logger
import torch
from typing import Literal
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ModelKind = Literal["embedding", "reranker"]
Settings = get_settings()
logger = get_logger(__name__)
def _build_anthropic(s: Settings):
    def mk(name: str, max_tokens: int, retries: int) -> ChatAnthropic:
        return ChatAnthropic(
            model=name,
            api_key=s.anthropic_api_key,
            max_tokens=max_tokens,
            timeout=s.llm_timeout_s,
            max_retries=retries,
            temperature=0,
        )

    # fallback only triggers if the primary fails BEFORE the first token; mid-stream failures propagate.
    answer = mk(s.llm_primary_model, s.max_output_tokens, s.llm_max_retries).with_fallbacks(
        [mk(s.llm_fallback_model, s.max_output_tokens, s.llm_max_retries)]
    )
    rewrite = mk(s.rewrite_model, 80, 0)
    return answer, rewrite


def _build_openai(s: Settings):
    from langchain_openai import ChatOpenAI

    def mk(max_tokens: int):
        return ChatOpenAI(model=s.openai_model, temperature=0, max_tokens=max_tokens, streaming=True)

    return mk(s.max_new_tokens), mk(80)


def _build_ollama(s: Settings):
    from langchain_ollama import ChatOllama

    def mk(num_predict: int,llm_model):
        kw = dict(
            model=llm_model,
            base_url=s.ollama_url,
            temperature=0,
            num_ctx=s.num_ctx,
            num_predict=num_predict,
            keep_alive=s.keep_alive,
        )
        try:  # Qwen3 "thinking" must be off for latency; the parameter exists in recent langchain-ollama
            return ChatOllama(**kw, reasoning=False)
        except Exception:
            return ChatOllama(**kw)

    return mk(s.max_new_tokens,s.ollama_model), mk(80,s.rewrite_model)


_PROVIDERS = {
    "anthropic": _build_anthropic,
    "openai": _build_openai,
    "ollama": _build_ollama,
}


def build_llms(s: Settings):
    """Returns (answer_llm, rewrite_llm) for the provider selected in settings."""
    try:
        builder = _PROVIDERS[s.provider]
    except KeyError:
        raise ValueError(
            f"Unknown provider {s.provider!r}; expected one of {sorted(_PROVIDERS)}"
        )
    return builder(s)
'''def build_llms(s: Settings):
    def mk(name: str, max_tokens: int, retries: int) -> ChatAnthropic:
        return ChatAnthropic(model=name, api_key=s.anthropic_api_key, max_tokens=max_tokens,
                             timeout=s.llm_timeout_s, max_retries=retries, temperature=0)

    # fallback only triggers if the primary fails BEFORE the first token; mid-stream failures propagate.
    answer = mk(s.llm_primary_model, s.max_output_tokens, s.llm_max_retries).with_fallbacks(
        [mk(s.llm_fallback_model, s.max_output_tokens, s.llm_max_retries)])
    rewrite = mk(s.rewrite_model, 80, 0)
    return answer, rewrite'''


'''def build_embeddings(s: Settings) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=s.EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True})'''

def build_embeddings(model_name: str, kind: ModelKind):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("%s: model=%s device=%s", kind, model_name, device)

    if kind == "embedding":
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device, "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        )
    if kind == "reranker":
        return HuggingFaceCrossEncoder(
            model_name=model_name,
            model_kwargs={"device": device},
        )
    raise ValueError(f"Unknown model kind: {kind!r}")

