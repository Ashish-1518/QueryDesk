from fastapi import APIRouter, Depends, Request, HTTPException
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
    try:
        # Remove the 'index' argument here
        return await answer_question(
            question=payload.question,
            user_id=user["sub"],
            doc_id=payload.doc_id,
            top_k=payload.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
