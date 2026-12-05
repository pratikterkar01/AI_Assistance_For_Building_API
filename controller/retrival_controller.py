from fastapi import APIRouter, Request,Depends
from modelclass.question_model import QuestionModel
from ragservices.retrieval_service import RetrivalService
from utils.logger import get_logger
import json
from ragservices.query_service import QueryService
from ragservices.graph_service import Deps
from ragservices.graph_retrieval_service import HybridRetriever
from qdrant_client import QdrantClient
from ragservices.rag_chain_service import RagChainService

router = APIRouter()
logger = get_logger(__name__)


def get_orchestrator(request: Request) -> QueryService:
    return request.app.state.orchestrator
def get_chain(query_service: QueryService = Depends(get_orchestrator)) -> RagChainService:
    return _get_or_create_chain(query_service)

_retrival = None

def _get_or_create_chain(query_service: QueryService) -> RagChainService:
    global _retrival
    if _retrival is None:
        retriever: HybridRetriever = query_service.d.retriever
        client: QdrantClient = retriever.vectorDBClient
        _retrival = RetrivalService(quadrant_client=client)
    return _retrival

@router.post("/retrival")
async def retrival_endpoint(item: QuestionModel,retrival: RetrivalService = Depends(get_chain)):
    ## here we have copied then start the parsing to the docline doc and save the text file of it
    question = dict(item)
    retival_chunks = retrival.retrive(question)
    return {
        "question": item.question,
        "retrival": retival_chunks,
    }
