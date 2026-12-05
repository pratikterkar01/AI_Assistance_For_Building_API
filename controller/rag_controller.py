from fastapi import APIRouter,Depends,Request
from ragservices.rag_chain_service import RagChainService
from utils.logger import get_logger
from fastapi.responses import StreamingResponse
import json
from ragservices.query_service import QueryService
from ragservices.graph_retrieval_service import HybridRetriever
from qdrant_client import QdrantClient
router = APIRouter()
logger = get_logger(__name__)


def get_orchestrator(request: Request) -> QueryService:
    return request.app.state.orchestrator
def get_chain(query_service: QueryService = Depends(get_orchestrator)) -> RagChainService:
    return _get_or_create_chain(query_service)

_chain = None

def _get_or_create_chain(query_service: QueryService) -> RagChainService:
    global _chain
    if _chain is None:
        retriever: HybridRetriever = query_service.d.retriever
        client:QdrantClient = retriever.vectorDBClient
        _chain = RagChainService(vector_db_client=client)
    return _chain
@router.post("/ask_question", tags=["ask_question"])
async def ask_question(query: str,chain: RagChainService = Depends(get_chain)):
    ## here we have copied then start the parsing to the docline doc and save the text file of it

    def generate():
        try:
            for ev in chain.ask_query(query, mode="stream"):
                if ev["type"] == "token":
                    yield ev["text"]
                else:
                    yield "\n\nCitations: " + json.dumps(ev["result"]["citations"])
        except Exception as e:
            yield f"\n\n[error] {e}"
        finally:
            #chain.client.close()  # runs after the answer is complete (or on error/disconnect)
            pass
    return StreamingResponse(generate(), media_type="text/plain")
