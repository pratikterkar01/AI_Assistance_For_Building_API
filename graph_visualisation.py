import asyncio, os

# must be set BEFORE the RAG settings are loaded
os.environ["RAG_USE_FAKES"] = "true"
os.environ["RAG_ENV"] = "dev"

from utils import get_settings as get_rag_settings     # your path to the RAG Settings
from ragservices.wiring_service import build_orchestrator
from utils.db_client import AsyncSessionLocal


async def main():
    svc = await build_orchestrator(get_rag_settings(), AsyncSessionLocal)        # fake mode ignores the session maker
    g = svc.graph.get_graph()                                       # drawable view of the compiled graph

    mermaid = g.draw_mermaid()
    with open("rag_graph.mmd", "w", encoding="utf-8") as f:
        f.write(mermaid)
    print(mermaid)                                                  # paste into https://mermaid.live

    try:                                                            # PNG: calls the mermaid.ink web service
        with open("rag_graph.png", "wb") as f:
            f.write(g.draw_mermaid_png())
        print("saved rag_graph.png")
    except Exception as e:
        print("PNG failed (needs internet):", e)


asyncio.run(main())