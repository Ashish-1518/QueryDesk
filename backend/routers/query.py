from fastapi import APIRouter, Depends, Request

from ..dependencies import get_current_user
from ..models.schemas import QueryRequest, QueryResponse
from ..services.retrieval import answer_question

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    request: Request,
    payload: QueryRequest,
    user: dict = Depends(get_current_user),
):
    """
    RAG Q&A endpoint. Always filters Qdrant by user_id so users can only
    retrieve chunks from documents they uploaded. Optionally scoped to a
    single document via doc_id.
    """
    return await answer_question(
        question=payload.question,
        index=request.app.state.index,
        user_id=user["sub"],
        doc_id=payload.doc_id,
        top_k=payload.top_k,
    )
