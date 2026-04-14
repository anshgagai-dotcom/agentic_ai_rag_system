from fastapi import APIRouter
from pydantic import BaseModel
from src.rag.retriever import search_docs

router = APIRouter()


# Request schema
class QueryRequest(BaseModel):
    query: str


@router.post("/query")
def query_rag(request: QueryRequest):
    result = search_docs(request.query)

    return {
        "query": request.query,
        "response": result
    }
    