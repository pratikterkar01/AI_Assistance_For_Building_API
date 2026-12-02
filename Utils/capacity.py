"""Capacity maths from the design brief. Run: python capacity.py"""
import math
from dataclasses import dataclass


@dataclass
class Brief:
    mau: int = 1_000_000
    dau_pct: float = 0.10
    queries_per_dau: int = 10
    peak_factor: float = 8.0
    secs_per_answer: float = 8.0
    in_tokens: int = 3000
    out_tokens: int = 400
    cache_hit: float = 0.30
    # sizing assumptions (tune after load test)
    streams_per_worker: int = 120      # concurrent SSE streams one uvicorn worker holds comfortably
    workers_per_pod: int = 2
    headroom: float = 1.5


def compute(b: Brief = Brief()) -> dict:
    dau = b.mau * b.dau_pct
    q_day = dau * b.queries_per_dau
    qps_avg = q_day / 86_400
    qps_peak = qps_avg * b.peak_factor
    llm_qps_peak = qps_peak * (1 - b.cache_hit)
    llm_q_day = q_day * (1 - b.cache_hit)
    conc_streams_peak = qps_peak * b.secs_per_answer          # Little's law: L = lambda * W
    conc_llm_peak = llm_qps_peak * b.secs_per_answer
    workers = math.ceil(conc_streams_peak * b.headroom / b.streams_per_worker)
    return {
        "DAU": dau,
        "queries/day": q_day,
        "avg QPS": round(qps_avg, 1),
        "peak QPS": round(qps_peak, 1),
        "peak LLM QPS (after cache)": round(llm_qps_peak, 1),
        "peak concurrent SSE streams": math.ceil(conc_streams_peak),
        "peak concurrent LLM calls": math.ceil(conc_llm_peak),
        "LLM input tokens/day": int(llm_q_day * b.in_tokens),
        "LLM output tokens/day": int(llm_q_day * b.out_tokens),
        "peak LLM input tokens/min": int(llm_qps_peak * 60 * b.in_tokens),
        "peak LLM output tokens/min": int(llm_qps_peak * 60 * b.out_tokens),
        "peak hybrid-retrieval searches/s (2 per miss)": round(llm_qps_peak * 2, 1),
        "uvicorn workers needed": workers,
        "pods (x workers_per_pod)": math.ceil(workers / b.workers_per_pod),
    }


if __name__ == "__main__":
    for k, v in compute().items():
        print(f"{k:50s} {v:>16,}" if isinstance(v, int) else f"{k:50s} {v:>16}")
